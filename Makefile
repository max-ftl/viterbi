debug: test.c viterbi.h
	gcc -o test test.c -lm -g -Wall -Wextra -Wpedantic -Wconversion -Wshadow -std=c17 -fsanitize=address,undefined

viterbi_python.so: viterbi_python.c viterbi.h
	gcc -fPIC --shared -o viterbi_python.so viterbi_python.c -lm -Wall -Wextra -Wpedantic -Wconversion -Wshadow -std=c17 $(shell python3.13-config --cflags --ldflags) -I.venv/lib/python3.13/site-packages/numpy/_core/include

clean:
	rm test
	rm viterbi_python
