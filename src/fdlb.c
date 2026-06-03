/*
 * FD-passing load balancer (Rinha de Backend 2026).
 *
 * Accepts TCP connections on LB_PORT and hands the *accepted socket fd* to one
 * of the API workers over a Unix SEQPACKET socket using SCM_RIGHTS, round-robin.
 * It never reads the request or writes the response: after the handoff the API
 * worker talks to the client directly. This removes the proxy hop entirely.
 *
 * Env:
 *   LB_PORT          (default 9999)
 *   API_SOCKETS      comma-separated unix socket paths of the backends
 *   LB_BACKLOG       listen backlog (default 65535)
 *   LB_ACCEPT_BATCH  max accepts per wakeup (default 128)
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <signal.h>
#include <unistd.h>
#include <time.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/stat.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>

#define MAX_BACKENDS 32

typedef struct {
    int fd; /* connected unix SEQPACKET socket to the backend */
} Backend;

static int getenv_int(const char *name, int fallback) {
    const char *v = getenv(name);
    if (!v || !*v) return fallback;
    int x = atoi(v);
    return x > 0 ? x : fallback;
}

static int connect_backend(const char *path) {
    int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    int snd = 256 * 1024;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &snd, sizeof(snd));
    struct sockaddr_un a;
    memset(&a, 0, sizeof(a));
    a.sun_family = AF_UNIX;
    strncpy(a.sun_path, path, sizeof(a.sun_path) - 1);
    if (connect(fd, (struct sockaddr *)&a, sizeof(a)) < 0) { close(fd); return -1; }
    return fd;
}

/* Send one fd to a backend over its control socket (1 dummy byte + SCM_RIGHTS). */
static int send_fd(int ctrl, int fd, int flags) {
    char dummy = 1;
    struct iovec iov = { .iov_base = &dummy, .iov_len = 1 };
    union {
        struct cmsghdr cm;
        char buf[CMSG_SPACE(sizeof(int))];
    } u;
    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = u.buf;
    msg.msg_controllen = sizeof(u.buf);
    struct cmsghdr *c = CMSG_FIRSTHDR(&msg);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(c), &fd, sizeof(int));
    for (;;) {
        ssize_t r = sendmsg(ctrl, &msg, MSG_NOSIGNAL | flags);
        if (r > 0) return 0;
        if (r < 0 && errno == EINTR) continue;
        return -1;
    }
}

static int wait_for_socket(const char *path) {
    for (int i = 0; i < 600; i++) {
        struct stat st;
        if (stat(path, &st) == 0) return 0;
        struct timespec ts = { 0, 100 * 1000 * 1000 };
        nanosleep(&ts, NULL);
    }
    return -1;
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);

    int port = getenv_int("LB_PORT", 9999);
    int backlog = getenv_int("LB_BACKLOG", 65535);
    int batch = getenv_int("LB_ACCEPT_BATCH", 128);

    const char *socks = getenv("API_SOCKETS");
    if (!socks || !*socks) socks = "/sockets/api1.sock,/sockets/api2.sock";

    Backend be[MAX_BACKENDS];
    int nb = 0;
    char *tmp = strdup(socks), *save = NULL;
    for (char *tok = strtok_r(tmp, ",", &save); tok && nb < MAX_BACKENDS;
         tok = strtok_r(NULL, ",", &save)) {
        fprintf(stderr, "[lb] waiting for %s\n", tok);
        if (wait_for_socket(tok) < 0) { fprintf(stderr, "[lb] timeout %s\n", tok); return 3; }
        int fd = -1;
        for (int t = 0; t < 100 && fd < 0; t++) {
            fd = connect_backend(tok);
            if (fd < 0) { struct timespec ts = {0, 100*1000*1000}; nanosleep(&ts, NULL); }
        }
        if (fd < 0) { fprintf(stderr, "[lb] cannot connect %s\n", tok); return 4; }
        be[nb++].fd = fd;
        fprintf(stderr, "[lb] connected %s (fd=%d)\n", tok, fd);
    }
    free(tmp);
    if (nb == 0) { fprintf(stderr, "[lb] no backends\n"); return 2; }

    int lfd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    int on = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    setsockopt(lfd, SOL_SOCKET, SO_REUSEPORT, &on, sizeof(on));
    setsockopt(lfd, IPPROTO_TCP, TCP_DEFER_ACCEPT, &on, sizeof(on));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(port);
    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) < 0) { perror("bind"); return 5; }
    if (listen(lfd, backlog) < 0) { perror("listen"); return 6; }

    fprintf(stderr, "[lb] listening :%d backlog=%d batch=%d backends=%d\n",
            port, backlog, batch, nb);

    int rr = 0;
    for (;;) {
        int accepted = 0;
        while (accepted < batch) {
            int cfd = accept4(lfd, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
            if (cfd < 0) {
                if (errno == EINTR) continue;
                break; /* EAGAIN: drained */
            }
            accepted++;
            setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
            setsockopt(cfd, IPPROTO_TCP, TCP_QUICKACK, &on, sizeof(on));
            int first = rr;
            rr = (rr + 1) % nb;
            int ok = 0;
            for (int o = 0; o < nb; o++) {
                int t = (first + o) % nb;
                if (send_fd(be[t].fd, cfd, MSG_DONTWAIT) == 0) { ok = 1; break; }
            }
            if (!ok) (void)send_fd(be[first].fd, cfd, 0); /* blocking fallback */
            close(cfd);
        }
        if (accepted == 0) {
            struct pollfd pfd = { .fd = lfd, .events = POLLIN, .revents = 0 };
            poll(&pfd, 1, -1);
        }
    }
}
