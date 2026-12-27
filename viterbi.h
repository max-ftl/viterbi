#ifndef VITERBI_H
#define VITERBI_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>

size_t vit_argmax(size_t length, double *array) {
    size_t max_index = 0;
    for(size_t i=1; i < length; ++i) {
        if(array[i] > array[max_index]) {
            max_index = i;
        }
    }
    return max_index;
}

typedef enum {
    VITERBI_SUCCESS,
    VITERBI_NO_OBSERVATIONS,
    VITERBI_NO_HIDDEN_STATES,
    VITERBI_MALLOC_ERROR
} ViterbiStatus;

ViterbiStatus viterbi(
        size_t num_hidden_states,
        size_t num_observations,
        size_t num_possible_observations,
        const double *initial_state_distribution,
        const double *state_transition_matrix,
        const double *observation_matrix,
        const size_t *observations,
        size_t *out_optimal_path,
        double *out_optimal_log_prob
    ) {
    // initial_state_distribution: #hidden_states
    // state_transition_matrix: #hidden_states * #hidden_states
    // P(next_step j | current_step i) = state_transition_matrix[i*num_hidden_states + j]
    // observation_matrix: #hidden_state * #observations
    // P(observation j | state i) = observation_matrix[i*num_possible_observations + j]
    // observations: #observations
    if(num_observations == 0) {
        return VITERBI_NO_OBSERVATIONS;
    }
    if(num_hidden_states == 0) {
        return VITERBI_NO_HIDDEN_STATES;
    }

    double *p = malloc(sizeof(double)*num_hidden_states);
    if(!p) return VITERBI_MALLOC_ERROR;
    for(size_t i=0; i < num_hidden_states; ++i) {
        p[i] =
            log(observation_matrix[i*num_possible_observations + observations[0]])
            + log(initial_state_distribution[i]);
    }

    double *next_p = malloc(sizeof(double)*num_hidden_states);
    if(!next_p) return VITERBI_MALLOC_ERROR;
    size_t *paths = malloc(sizeof(size_t)*num_hidden_states*(num_observations - 1));
    if(!paths) return VITERBI_MALLOC_ERROR;
    for(size_t step = 1; step < num_observations; ++step) {
        for(size_t state = 0; state < num_hidden_states; ++state) {
            paths[state + num_hidden_states*(step-1)] = 0;
            next_p[state] = -INFINITY;
            double max_log_prob = -INFINITY;
            for(size_t previous_state = 0; previous_state < num_hidden_states; ++previous_state) {
               double log_prob = log(state_transition_matrix[previous_state*num_hidden_states + state])
                   + p[previous_state]
                   + log(observation_matrix[state*num_possible_observations + observations[step]]);
               if(log_prob > max_log_prob) {
                   max_log_prob = log_prob;
                   next_p[state] = max_log_prob;
                   paths[state + num_hidden_states*(step-1)] = previous_state;
               }
            }
        }
        double *temp = next_p;
        next_p = p;
        p = temp;
    }
    size_t opt_index = vit_argmax(num_hidden_states, p);
    *out_optimal_log_prob = p[opt_index];
    out_optimal_path[num_observations - 1] = opt_index;
    size_t index = opt_index;
    for(size_t i = num_observations - 2; i != SIZE_MAX; --i) {
        out_optimal_path[i] = paths[index + num_hidden_states*i];
        index = paths[index];
    }

    free(p);
    free(next_p);
    free(paths);
    return VITERBI_SUCCESS;
}

#endif
