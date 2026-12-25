#pragma once
struct pollfd { int fd; short events; short revents; };
#define POLLIN 1
extern "C" int poll(pollfd *p, unsigned long n, int timeoutMs);
