package main

import (
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"
	"time"
)

type watchedListener struct {
	net.Listener
	closed chan struct{}
}

func (l watchedListener) Close() error {
	err := l.Listener.Close()
	close(l.closed)
	return err
}

func TestGamingDrain(t *testing.T) {
	for _, active := range []bool{false, true} {
		if active {
			t.Setenv("LEASE_MODEL", "test-drain")
		}
		finish := make(chan struct{})
		backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Write([]byte("start"))
			w.(http.Flusher).Flush()
			if r.URL.Path != "/v1/chat/completions" {
				<-r.Context().Done()
				return
			}
			<-finish
			w.Write([]byte("end"))
		}))
		lease, manager, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		ln, err := net.Listen("tcp4", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		closed, released := make(chan struct{}), make(chan struct{})
		go func() {
			serve(lease, backend.Listener.Addr().String(), nil, watchedListener{ln, closed})
			close(released)
		}()
		url := "http://" + ln.Addr().String()
		for _, path := range []string{"/api/logs/stream?after=1", "/api/state/stream"} {
			feed, err := http.Get(url + path)
			if err != nil {
				t.Fatal(err)
			}
			defer feed.Body.Close()
		}
		var stream *http.Response
		if active {
			stream, err = http.Post(url+"/v1/chat/completions", "application/json", nil)
			if err != nil {
				t.Fatal(err)
			}
		}
		if active {
			control, err := net.Dial("unix", "/tmp/release-test-drain")
			if err != nil {
				t.Fatal(err)
			}
			control.Close()
		} else {
			manager.Write([]byte("D"))
		}
		<-closed
		if _, err := http.Get(url); err == nil {
			t.Fatal("accepted work after drain")
		}
		if active {
			select {
			case <-released:
				t.Fatal("released before stream completed")
			default:
			}
			close(finish)
			body, err := io.ReadAll(stream.Body)
			stream.Body.Close()
			if err != nil || string(body) != "startend" {
				t.Fatalf("truncated response: %q %v", body, err)
			}
		}
		select {
		case <-released:
		case <-time.After(2 * time.Second):
			t.Fatal("lease not released")
		}
		manager.Close()
		backend.Close()
	}
}
