package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestAdmission(t *testing.T) {
	for _, state := range []string{"draining", "blocked", "available"} {
		for _, tc := range []struct {
			method, path, body string
			gpu                bool
		}{
			{"POST", "/v1/chat/completions", `{"model":"fast","stream":true}`, true},
			{"POST", "/v1/audio/speech", `{"model":"fish-s2"}`, true},
			{"GET", "/comfyui/system_stats", "", true},
			{"POST", "/comfyui/prompt", "{}", true},
			{"GET", "/audiocpp/health", "", true},
			{"POST", "/audioapi/v1/tasks/run", "{}", true},
			{"POST", "/v1/audio/speech", `{"input":"hello","model":"kokoro"}`, false},
			{"POST", "/v1/audio/transcriptions", "audio", false},
			{"GET", "/v1/models", "", false},
		} {
			deny := tc.gpu && state != "available"
			next := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, err := io.ReadAll(r.Body)
				if deny || err != nil || string(body) != tc.body {
					t.Fatalf("%s %s: unexpected forwarding: %q", state, tc.path, body)
				}
				w.WriteHeader(204)
			})
			w := httptest.NewRecorder()
			gateway(next, func() string { return state }).ServeHTTP(w, httptest.NewRequest(tc.method, tc.path, strings.NewReader(tc.body)))
			if deny {
				var resp struct{ Error struct{ Code string } }
				if w.Code != 503 || w.Header().Get("Retry-After") != "30" || json.Unmarshal(w.Body.Bytes(), &resp) != nil || resp.Error.Code != "gaming_active" {
					t.Fatalf("%s %s: %v", state, tc.path, w)
				}
			} else if w.Code != 204 {
				t.Fatalf("%s %s unexpectedly blocked", state, tc.path)
			}
		}
	}
}

func TestDispatch(t *testing.T) {
	api := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(401) })
	legacy := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(204) })
	for path, want := range map[string]int{"/v1/models": 401, "/idleforge/v1/jobs": 401, "/comfyui/ws": 204, "/idleforge/status": 204} {
		w := httptest.NewRecorder()
		dispatch(api, legacy).ServeHTTP(w, httptest.NewRequest("GET", path, nil))
		if w.Code != want {
			t.Errorf("%s: %d", path, w.Code)
		}
	}
}

func TestAvailability(t *testing.T) {
	for _, state := range []string{"available", "draining", "blocked", "unknown"} {
		w := httptest.NewRecorder()
		gateway(nil, func() string { return state }).ServeHTTP(w, httptest.NewRequest("GET", "/idleforge/status", nil))
		var resp struct {
			Gaming bool
			GPU struct {
				Available bool
				State, Reason string
			}
		}
		if json.Unmarshal(w.Body.Bytes(), &resp) != nil || resp.GPU.State != state || resp.GPU.Available != (state == "available") || resp.Gaming != (state == "blocked" || state == "draining") || (resp.Gaming && resp.GPU.Reason != "gaming_active") {
			t.Fatal(w.Body.String())
		}
	}
}
