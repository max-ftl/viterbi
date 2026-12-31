#include "viterbi.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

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

void print_array(size_t length, const size_t *array) {
    printf("[");
    for(size_t i = 0; i < length; ++i) {
        printf("%zu", array[i]);
        if(i + 1 != length) printf(", ");
    }
    printf("]");
}

void run_test_case(test_case_t *test_case) {
    printf("Running test case \"%s\"\n", test_case->case_name);
    size_t *out_optimal_path = malloc(sizeof(size_t)*test_case->observation_length);
    double out_optimal_log_prob;
    ViterbiStatus status = viterbi(
        test_case->num_hidden_states,
        test_case->observation_length,
        test_case->num_possible_observations,
        test_case->initial_state_distribution,
        test_case->state_transistion_matrix,
        test_case->observation_matrix,
        test_case->observations,
        out_optimal_path,
        &out_optimal_log_prob
    );
    assert(status == VITERBI_SUCCESS);
    double out_prob = exp(out_optimal_log_prob);
    printf("Expected probability: %f, actual probability: %f\n", test_case->expected_optimal_probability, out_prob);
    assert(fabs(out_prob - test_case->expected_optimal_probability) < 1e-9);
    printf("Expected path: "); print_array(test_case->observation_length, test_case->expected_optimal_path); printf("\n");
    printf("Actual path: "); print_array(test_case->observation_length, out_optimal_path); printf("\n");
    for(size_t i=0; i < test_case->observation_length; ++i) {
        assert(out_optimal_path[i] == test_case->expected_optimal_path[i]);
    }
    free(out_optimal_path);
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
        .expected_optimal_probability = 0.4
    };
    test_case_t case_4 = {
        .num_hidden_states = 1,
        .observation_length = 2,
        .initial_state_distribution = (double[]){ 1.0 },
        .state_transistion_matrix = (double[]){ 1.0 },
        .observation_matrix = (double[]){ 1.0 },
        .observations = (size_t[]) { 0, 0 },

        .case_name = "One state, two observations, one possible observation",

        .expected_optimal_path = (size_t[]){ 0, 0 },
        .expected_optimal_probability = 1.0
    };
    test_case_t case_5 = {
        .num_hidden_states = 2,
        .num_possible_observations = 1,
        .observation_length = 2,
        .initial_state_distribution = (double[]){ 0.5, 0.5 },
        .state_transistion_matrix = (double[]){ 0.5, 0.5, 0.5, 0.5 },
        .observation_matrix = (double[]){ 1.0, 1.0 },
        .observations = (size_t[]) { 0, 0 },

        .case_name = "Two states, two observations, one possible observation",

        .expected_optimal_path = (size_t[]){ 0, 0 },
        .expected_optimal_probability = 0.25
    };
    test_case_t case_6 = {
        .num_hidden_states = 2,
        .num_possible_observations = 2,
        .observation_length = 2,
        .initial_state_distribution = (double[]){ 0.5, 0.5 },
        .state_transistion_matrix = (double[]){ 0.5, 0.5, 0.5, 0.5 },
        .observation_matrix = (double[]){ 0.5, 0.5, 0.5, 0.5 },
        .observations = (size_t[]) { 0, 0 },

        .case_name = "Two states, two observations, two possible observations",

        .expected_optimal_path = (size_t[]){ 0, 0 },
        // Every possible sequence of observations and state should have the same prob.
        .expected_optimal_probability = 1./16.
    };
    test_case_t case_7 = {
        .num_hidden_states = 2,
        .num_possible_observations = 2,
        .observation_length = 3,
        .initial_state_distribution = (double[]){ 0.5, 0.5 },
        .state_transistion_matrix = (double[]){
            0., 1.,
            1., 0.
        },
        .observation_matrix = (double[]){
            0.5, 0.5,
            0.6, 0.4
        },
        .observations = (size_t[]) { 0, 0, 0 },

        .case_name = "After initial state, transition is deterministic",

        .expected_optimal_path = (size_t[]){ 1, 0, 1 },
        // Every possible sequence of observations and state should have the same prob.
        .expected_optimal_probability = 0.5 * (0.6 * 0.5 * 0.6)
    };
    test_case_t case_8 = {
        .num_hidden_states = 2,
        .num_possible_observations = 2,
        .observation_length = 3,
        .initial_state_distribution = (double[]){ 0.5, 0.5 },
        .state_transistion_matrix = (double[]){
            0., 1.,
            1., 0.
        },
        .observation_matrix = (double[]){
            0.5, 0.5,
            0.999, 0.001
        },
        .observations = (size_t[]) { 0, 1, 1 },

        .case_name = "Almost impossible observations",

        .expected_optimal_path = (size_t[]){ 1, 0, 1 },
        .expected_optimal_probability = 0.5 * (0.999 * 0.5 * 0.001)
    };
    test_case_t case_9 = {
        .num_hidden_states = 3,
        .num_possible_observations = 2,
        .observation_length = 5,
        .initial_state_distribution = (double[]){ 0.9, 0.05, 0.05 },
        .state_transistion_matrix = (double[]){
            0.05, 0.9, 0.05,
            0.05, 0.05, 0.9,
            0.05, 0.05, 0.9
        },
        .observation_matrix = (double[]){
            0.5, 0.5,
            0.5, 0.5,
            0.5, 0.5,
        },
        .observations = (size_t[]) { 0, 1, 1, 1, 0 },

        .case_name = "Observations indifferent, one clear best state path",

        .expected_optimal_path = (size_t[]){ 0, 1, 2, 2, 2 },
        .expected_optimal_probability = 0.9 * (0.9*0.9*0.9*0.9) * 0.5*0.5*0.5*0.5*0.5,
    };
    test_case_t case_10 = {
        .num_hidden_states = 2,
        .num_possible_observations = 3,
        .observation_length = 3,
        .initial_state_distribution = (double[]){ 0.6, 0.4 },
        .state_transistion_matrix = (double[]){
            0.7, 0.3,
            0.4, 0.6,
        },
        .observation_matrix = (double[]){
            0.5, 0.4, 0.1,
            0.1, 0.3, 0.6,
        },
        .observations = (size_t[]) { 0, 1, 2 },

        .case_name = "https://en.wikipedia.org/wiki/Viterbi_algorithm#Example",

        .expected_optimal_path = (size_t[]){ 0, 0, 1 },
        .expected_optimal_probability = 0.01512,
    };
    run_test_case(&case_1);
    printf("\n");
    run_test_case(&case_2);
    printf("\n");
    run_test_case(&case_3);
    printf("\n");
    run_test_case(&case_4);
    printf("\n");
    run_test_case(&case_5);
    printf("\n");
    run_test_case(&case_6);
    printf("\n");
    run_test_case(&case_7);
    printf("\n");
    run_test_case(&case_8);
    printf("\n");
    run_test_case(&case_9);
    printf("\n");
    run_test_case(&case_10);
    printf("\n");
    printf("All tests passed :)\n");
    return 0;
}
