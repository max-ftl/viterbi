debug: test.c viterbi.h
	gcc -o test test.c -lm -g -Wall -Wextra -Wpedantic -Wconversion -Wshadow -std=c17 -fsanitize=address,undefined

viterbi_python.so: viterbi_python.c viterbi.h
	gcc --shared -o viterbi_python.so viterbi_python.c -lm -g -Wall -Wextra -Wpedantic -Wconversion -Wshadow -std=c17 -fsanitize=address,undefined $(shell python3-config --cflags --ldflags)

clean:
	rm test
	rm viterbi_python
