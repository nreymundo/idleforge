// One HTTP server per GPU lease. Shutdown closes idle keep-alives and
// listeners, but waits for admitted requests, including streaming responses.
package main

import (
	"context"
	"errors"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/signal"
	"strconv"
	"sync/atomic"
	"syscall"
	"time"
)

func serve(lease *os.File, target string, transport http.RoundTripper, listeners ...net.Listener) {
	proxy := httputil.NewSingleHostReverseProxy(&url.URL{Scheme: "http", Host: target})
	proxy.FlushInterval = -1
	proxy.Transport = transport
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM, syscall.SIGINT)
	defer stop()
	var release atomic.Bool
	// A release request closes admission exactly like the manager's drain byte.
	// The model-specific socket lives only in the router container's /tmp.
	if model := os.Getenv("LEASE_MODEL"); model != "" {
		path := "/tmp/release-" + model
		os.Remove(path)
		control, err := net.Listen("unix", path)
		if err != nil {
			log.Fatal(err)
		}
		defer control.Close()
		go func() {
			if conn, err := control.Accept(); err == nil {
				release.Store(true)
				stop()
				conn.Close()
			}
		}()
	}
	server := &http.Server{ReadHeaderTimeout: 10 * time.Second, Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Basalt's dashboard feeds never finish. Only generation should hold the lease.
		if r.Method == http.MethodGet && (r.URL.Path == "/api/logs/stream" || r.URL.Path == "/api/state/stream") {
			feed, cancel := context.WithCancel(r.Context())
			defer cancel()
			defer context.AfterFunc(ctx, cancel)()
			r = r.WithContext(feed)
		}
		proxy.ServeHTTP(w, r)
	})}
	for _, listener := range listeners {
		go func() {
			if err := server.Serve(listener); !errors.Is(err, http.ErrServerClosed) {
				log.Print(err)
				stop()
			}
		}()
	}
	go func() {
		// Drain on the manager's D byte or loss of the control connection.
		var command [1]byte
		lease.Read(command[:])
		stop()
	}()
	<-ctx.Done()
	if err := server.Shutdown(context.Background()); err != nil {
		log.Print(err)
	}
	if os.Getenv("LEASE_MODEL") == "qwen4" && !release.Load() {
		lease.Write([]byte("P"))
	}
	lease.Close()
}

func main() {
	if len(os.Args) == 2 && os.Args[1] == "gateway" {
		runGateway()
		return
	}
	fd, err := strconv.Atoi(os.Args[1])
	if err != nil {
		log.Fatal(err)
	}
	ports := []string{os.Args[2]}
	if os.Args[3] == "18188" {
		// HEISS reads metadata and opens progress sockets without waking a model.
		ports = append(ports, "18188")
	}
	if os.Args[3] == "18081" {
		// Basalt UI access must not wake or switch models.
		ports = append(ports, "18082")
	}
	var listeners []net.Listener
	for _, port := range ports {
		listener, err := net.Listen("tcp4", "127.0.0.1:"+port)
		if err != nil {
			log.Fatal(err)
		}
		listeners = append(listeners, listener)
	}
	transport := &http.Transport{DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
		return (&net.Dialer{}).DialContext(ctx, "unix", "/transport/backend")
	}}
	serve(os.NewFile(uintptr(fd), "lease"), "127.0.0.1:"+os.Args[3], transport, listeners...)
}
