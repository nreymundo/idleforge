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
	"path/filepath"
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

// In-flight requests hold shared locks on /tmp/busy; an exclusive probe
// conflicts with any of them. The file stays present so every lock and probe
// refers to the same inode, and the kernel releases locks on any exit.
func gpuBusy() bool {
	f, err := os.OpenFile("/tmp/busy", os.O_CREATE|os.O_RDWR, 0o666)
	if err != nil {
		return false
	}
	defer f.Close()
	return syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) != nil
}

func status(w http.ResponseWriter, state string) {
	cpu := false
	client := http.Client{Timeout: time.Second}
	if resp, err := client.Get("http://127.0.0.1:18190/health"); err == nil {
		cpu = resp.StatusCode == http.StatusOK
		resp.Body.Close()
	}
	gaming := state == "blocked" || state == "draining"
	// In-flight requests hold shared locks; the manager marks lease startup and
	// Comfy leases. Busy is reported separately from availability.
	busy := gpuBusy()
	if _, err := os.Stat("/control/leased"); err == nil {
		busy = true
	}
	gpu := map[string]any{"available": state == "available", "busy": busy, "state": state}
	if state != "unknown" {
		markers, _ := filepath.Glob("/control/parked-*")
		parked := make([]string, 0, len(markers))
		for _, marker := range markers {
			parked = append(parked, strings.TrimPrefix(filepath.Base(marker), "parked-"))
		}
		gpu["parked_models"] = parked
		if _, err := os.Stat("/control/parked-qwen4"); err == nil {
			gpu["parked"] = "qwen4"
		}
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

// Typed models never open the Basalt UI listener on 18082.
var typedModels = map[string]bool{"d3-nano": true, "decide": true, "qwen25-coder-fim": true, "autocomplete": true}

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
			strings.HasPrefix(path, "/audioapi/") || typedPath(path) ||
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
// typedPath reports whether the first segment, after an optional /upstream/
// prefix, names a typed model; the raw FIM endpoint stays protected too.
func typedPath(p string) bool {
	seg := strings.TrimPrefix(p, "/")
	seg = strings.TrimPrefix(seg, "upstream/")
	first, _, _ := strings.Cut(seg, "/")
	return typedModels[first] || first == "infill"
}

func dispatch(api, legacy http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		p := r.URL.Path
		if typedPath(p) {
			http.Error(w, "not found", http.StatusNotFound)
			return
		}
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
		if err != nil {
			conn, err = net.DialTimeout("unix", "/control/evict-"+model, time.Second)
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
