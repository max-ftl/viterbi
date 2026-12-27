#ifndef VITERBI_H
#define VITERBI_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>

size_t argmax(size_t length, double *array) {
    size_t max_index = 0;
    for(size_t i=1; i < length; ++i) {
        if(array[i] > array[max_index]) {
            max_index = i;
        }
    }
    return max_index;
}

double trunc_prob(double probability) {
    static const double epsilon = 1e-11;
    return fmax(probability, epsilon);
}

double trunc_log(double probability) {
    return log(trunc_prob(probability));
}


double viterbi(
        size_t num_hidden_states,
        size_t num_observations,
        double *initial_state_distribution,
        double *state_transistion_matrix,
        double *observation_matrix,
        size_t *observations,
        size_t *out_optimal_path
    ) {
    // initial_state_distribution: #hidden_states
    // state_transistion_matrix: #hidden_states * #hidden_states
    // P(next_step j | current_step i) = state_transistion_matrix[i + j*num_hidden_states]
    // observation_matrix: #hidden_state * #observations
    // P(observation j | state i) = observation_matrix[i + j*num_hidden_states]
    // observations: #observations
    if(num_observations == 0) {
        return -1.0;
    }

    double *p = malloc(sizeof(double)*num_hidden_states);
    for(size_t i=0; i < num_hidden_states; ++i) {
        p[i] =
            log(observation_matrix[i + observations[0]*num_hidden_states])
            + log(initial_state_distribution[i]);
    }

    double *next_p = malloc(sizeof(double)*num_hidden_states);
    size_t *paths = malloc(sizeof(size_t)*num_hidden_states*(num_observations - 1));
    for(size_t step = 1; step < num_observations; ++step) {
        for(size_t state = 0; state < num_hidden_states; ++state) {
            paths[state + num_hidden_states*(step-1)] = 0;
            next_p[state] = -INFINITY;
            double max_log_prob = -INFINITY;
            for(size_t previous_state = 0; previous_state < num_hidden_states; ++previous_state) {
               double log_prob = log(state_transistion_matrix[state + previous_state*num_hidden_states])
                   + p[previous_state]
                   + log(observation_matrix[state + num_hidden_states*observations[step]]);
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
    size_t opt_index = argmax(num_hidden_states, p);
    double opt_log_prob = p[opt_index];
    out_optimal_path[num_observations - 1] = opt_index;
    size_t index = opt_index;
    for(size_t i = num_observations - 2; i != SIZE_MAX; --i) {
        out_optimal_path[i] = paths[index];
        index = paths[index];
    }

    free(p);
    free(next_p);
    free(paths);
    return opt_log_prob;
}

#endif
