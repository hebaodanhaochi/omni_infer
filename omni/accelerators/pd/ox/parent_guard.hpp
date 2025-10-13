#pragma once
// Parent-death guard: make child exit when parent dies (best effort).
// - On Linux: set PDEATHSIG=SIGTERM; optionally watch PARENT_FD for EOF.
// - On non-Linux: no-op (you can still use the pipe watch if you pass PARENT_FD).

#include <csignal>
#include <thread>
#include <cstdlib>   // std::getenv, std::atoi
#include <cerrno>
#if defined(__linux__)
  #include <unistd.h>    // getppid, read, close
  #include <sys/prctl.h> // prctl, PR_SET_PDEATHSIG
#else
  // Fallbacks for non-Linux; only pipe-watch part may work if you provide a valid FD.
  #include <unistd.h>
#endif

inline void install_parent_death_mechanism() {
#if defined(__linux__)
  // 1) Ask kernel to deliver SIGTERM when parent dies
  (void) ::prctl(PR_SET_PDEATHSIG, SIGTERM);

  // If parent already dead (ppid==1), exit quickly to avoid running orphaned
  if (::getppid() == 1) {
    std::raise(SIGTERM);
  }
#endif

  // 2) Optional: if parent provided a pipe FD via env PARENT_FD, watch for EOF
  if (const char* s = std::getenv("PARENT_FD")) {
    int pfd = std::atoi(s);
    if (pfd > 0) {
      std::thread([pfd]() {
        char ch;
        for (;;) {
          ssize_t n = ::read(pfd, &ch, 1);
          if (n == 0) {
            // EOF => parent died or closed write end; self-terminate
            std::raise(SIGTERM);
            break;
          }
          if (n < 0) {
            if (errno == EINTR) continue;
            break; // read error; give up the watcher
          }
        }
        (void) ::close(pfd);
      }).detach();
    }
  }
}