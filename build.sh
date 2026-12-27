#!/bin/bash

gcc -o main main.c -lm -g -Wall -Wextra -Wpedantic -Wconversion -Wshadow -std=c17 -fsanitize=address,undefined && ./main
