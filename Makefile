debug: test.c viterbi.h
	gcc -o test test.c -lm -g -Wall -Wextra -Wpedantic -Wconversion -Wshadow -std=c17 -fsanitize=address,undefined

clean:
	rm -f test

.PHONY: clean
