package main

import (
	"bytes"
	"encoding/json"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

func policy() string {
	conn, err := net.DialTimeout("unix", "/control/status", time.Second)
	if err != nil {
		return "unknown"
	}
	defer conn.Close()
	conn.SetReadDeadline(time.Now().Add(time.Second))
	state, err := io.ReadAll(conn)
	if err != nil || len(state) == 0 {
		return "unknown"
	}
	return string(state)
}

func status(w http.ResponseWriter, state string) {
	cpu := false
	client := http.Client{Timeout: time.Second}
	if resp, err := client.Get("http://127.0.0.1:18190/health"); err == nil {
		cpu = resp.StatusCode == http.StatusOK
		resp.Body.Close()
	}
	gaming := state == "blocked" || state == "draining"
	gpu := map[string]any{"available": state == "available", "state": state}
	if _, err := os.Stat("/control/parked-qwen4"); err == nil && state != "unknown" {
		gpu["parked"] = "qwen4"
	}
	if gaming {
		gpu["reason"] = "gaming_active"
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	json.NewEncoder(w).Encode(map[string]any{"gaming": gaming, "gpu": gpu, "cpu": map[string]bool{"available": cpu}})
}

// Only speech synthesis shares a JSON endpoint between CPU and GPU models.
func cpuSpeech(r *http.Request) bool {
	if r.URL.Path != "/v1/audio/speech" {
		return false
	}
	body := r.Body
	var prefix bytes.Buffer
	var payload struct{ Model string }
	err := json.NewDecoder(io.TeeReader(io.LimitReader(body, 1<<20), &prefix)).Decode(&payload)
	r.Body = struct {
		io.Reader
		io.Closer
	}{io.MultiReader(&prefix, body), body}
	return err != nil || payload.Model == "kokoro"
}

func gateway(next http.Handler, readPolicy func() string) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path := r.URL.Path
		if path == "/idleforge/status" {
			if r.Method != http.MethodGet {
				w.Header().Set("Allow", "GET")
				w.WriteHeader(http.StatusMethodNotAllowed)
				return
			}
			status(w, readPolicy())
			return
		}
		gpu := path == "/comfyui" || strings.HasPrefix(path, "/comfyui/") ||
			path == "/audiocpp" || strings.HasPrefix(path, "/audiocpp/") ||
			strings.HasPrefix(path, "/audioapi/") ||
			(r.Method == "POST" && strings.HasPrefix(path, "/v1/") &&
				path != "/v1/audio/transcriptions" && path != "/v1/audio/translations" &&
				path != "/v1/audio/alignments" && path != "/v1/audio/align")
		if gpu && r.Method != "OPTIONS" {
			state := readPolicy()
			if (state == "blocked" || state == "draining") && !cpuSpeech(r) {
				w.Header().Set("Content-Type", "application/json")
				w.Header().Set("Cache-Control", "no-store")
				w.Header().Set("Retry-After", "30")
				w.WriteHeader(http.StatusServiceUnavailable)
				io.WriteString(w, `{"error":{"code":"gaming_active","message":"GPU inference is paused while gaming or finishing queued work. Retry later."}}`)
				return
			}
		}
		next.ServeHTTP(w, r)
	})
}

// Keep UI sockets on their original path. API inference re-enters the policy
// handler on the internal listener, never the public dispatch loop.
func dispatch(api, legacy http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		p := r.URL.Path
		if strings.HasPrefix(p, "/v1/") || strings.HasPrefix(p, "/idleforge/v1/") ||
			p == "/docs" || p == "/openapi.json" {
			api.ServeHTTP(w, r)
			return
		}
		legacy.ServeHTTP(w, r)
	})
}

func runGateway() {
	listener, err := net.Listen("tcp4", "127.0.0.1:8080")
	if err != nil {
		log.Fatal(err)
	}
	cmd := exec.Command("llama-swap", "-config", "/config.yaml", "-listen", "127.0.0.1:18080")
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	if err := cmd.Start(); err != nil {
		log.Fatal(err)
	}
	signals := make(chan os.Signal, 1)
	signal.Notify(signals, syscall.SIGTERM, syscall.SIGINT)
	go func() { cmd.Process.Signal(<-signals) }()
	proxy := httputil.NewSingleHostReverseProxy(&url.URL{Scheme: "http", Host: "127.0.0.1:18080"})
	inference := gateway(proxy, policy)
	private := http.NewServeMux()
	private.Handle("/", inference)
	private.HandleFunc("POST /idleforge/release/{model}", func(w http.ResponseWriter, r *http.Request) {
		model := r.PathValue("model")
		if strings.ContainsAny(model, "/\\") {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		conn, err := net.DialTimeout("unix", "/tmp/release-"+model, time.Second)
		if err != nil && model == "qwen4" {
			conn, err = net.DialTimeout("unix", "/control/evict-qwen4", time.Second)
		}
		if err != nil {
			w.WriteHeader(http.StatusConflict)
			return
		}
		conn.Close()
		w.WriteHeader(http.StatusAccepted)
	})
	internal := http.Server{Addr: "127.0.0.1:18079", Handler: private, ReadHeaderTimeout: 10 * time.Second}
	go func() { log.Fatal(internal.ListenAndServe()) }()
	api := httputil.NewSingleHostReverseProxy(&url.URL{Scheme: "http", Host: "127.0.0.1:18191"})
	api.FlushInterval = -1
	server := http.Server{Handler: dispatch(api, inference), ReadHeaderTimeout: 10 * time.Second}
	go func() { log.Fatal(server.Serve(listener)) }()
	if err := cmd.Wait(); err != nil {
		log.Fatal(err)
	}
}
