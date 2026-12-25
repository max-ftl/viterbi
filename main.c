#include "viterbi.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    size_t num_hidden_states;
    size_t num_possible_observations;
    size_t observation_length;
    double *initial_state_distribution;
    double *state_transistion_matrix;
    double *observation_matrix;
    size_t *observations;

    const char *case_name;

    size_t *expected_optimal_path;
    double expected_optimal_probability;
} test_case_t;

void run_test_case(test_case_t *test_case) {
    printf("Running test case \"%s\"\n", test_case->case_name);
    size_t *out_optimal_path = malloc(sizeof(size_t)*test_case->num_hidden_states);
    double out_prob = viterbi(
        test_case->num_hidden_states,
        test_case->num_possible_observations,
        test_case->observation_length,
        test_case->initial_state_distribution,
        test_case->state_transistion_matrix,
        test_case->observation_matrix,
        test_case->observations,
        out_optimal_path
    );
    printf("Expected probability: %f, actual probability: %f\n", test_case->expected_optimal_probability, out_prob);
    assert(fabs(out_prob - test_case->expected_optimal_probability) < 1e-9);
    for(size_t i=0; i < test_case->observation_length; ++i) {
        assert(out_optimal_path[i] == test_case->expected_optimal_path[i]);
    }
}

int main() {
    test_case_t case_1 = {
        .num_hidden_states = 1,
        .num_possible_observations = 1,
        .observation_length = 1,
        .initial_state_distribution = (double[]){ 1.0 },
        .state_transistion_matrix = (double[]){ 1.0 },
        .observation_matrix = (double[]){ 1.0 },
        .observations = (size_t[]) { 0 },

        .case_name = "One state one observation",

        .expected_optimal_path = (size_t[]){ 0 },
        .expected_optimal_probability = 1.0
    };
    test_case_t case_2 = {
        .num_hidden_states = 2,
        .num_possible_observations = 1,
        .observation_length = 1,
        .initial_state_distribution = (double[]){ .4, .6 },
        .state_transistion_matrix = (double[]){ .5, .5, .5, .5 },
        .observation_matrix = (double[]){ 1.0, 1.0 },
        .observations = (size_t[]) { 0 },

        .case_name = "Two states one observation",

        .expected_optimal_path = (size_t[]){ 1 },
        .expected_optimal_probability = .6
    };
    test_case_t case_3 = {
        .num_hidden_states = 1,
        .num_possible_observations = 2,
        .observation_length = 1,
        .initial_state_distribution = (double[]){ 1.0 },
        .state_transistion_matrix = (double[]){ 1.0 },
        .observation_matrix = (double[]){ 0.6, 0.4 },
        .observations = (size_t[]) { 1 },

        .case_name = "One state two observations",

        .expected_optimal_path = (size_t[]){ 0 },
        .expected_optimal_probability = 1.0
    };
    test_case_t case_4 = {
        .num_hidden_states = 1,
        .num_possible_observations = 1,
        .observation_length = 2,
        .initial_state_distribution = (double[]){ 1.0 },
        .state_transistion_matrix = (double[]){ 1.0 },
        .observation_matrix = (double[]){ 1.0 },
        .observations = (size_t[]) { 0, 0 },

        .case_name = "One state one, two observations, one possible observation",

        .expected_optimal_path = (size_t[]){ 0, 0 },
        .expected_optimal_probability = 1.0
    };
    run_test_case(&case_1);
    run_test_case(&case_2);
    run_test_case(&case_3);
    run_test_case(&case_4);
    printf("All tests passed :)\n");
    return 0;
}
