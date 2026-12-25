#pragma once
extern "C" int fake_close(int fd);
#define close fake_close
