#ifndef VITERBI_H
#define VITERBI_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

void normalize(size_t num_hidden_states, double *unnormalized_state_distribution) {
    double sum = 0;
    for(size_t i=0; i < num_hidden_states; ++i) {
        sum += unnormalized_state_distribution[i];
    }
    for(size_t i=0; i < num_hidden_states; ++i) {
        unnormalized_state_distribution[i] /= sum;
    }
}

size_t argmax(size_t length, double *array) {
    double max_value = -INFINITY;
    size_t max_index = -1;
    for(int i=length-1; i >= 0; --i) {
        if(array[i] >= max_value) {
            max_index = i;
            max_value = array[i];
        }
    }
    return max_index;
}


double viterbi(
        size_t num_hidden_states,
        size_t num_possible_observations,
        size_t observation_length,
        double *initial_state_distribution,
        double *state_transistion_matrix,
        double *observation_matrix,
        size_t *observations,
        size_t *out_optimal_path
    ) {
    if(observation_length == 0) {
        return -1.0;
    }

    double *opt_prob_to_state = malloc(sizeof(double)*observation_length);
    for(size_t i=0; i < num_hidden_states; ++i) {
        opt_prob_to_state[i] = observation_matrix[i + num_hidden_states*observations[0]] * initial_state_distribution[i];
    }
    normalize(num_hidden_states, opt_prob_to_state);

    double *next_opt_prob_to_state = malloc(sizeof(double)*observation_length);
    size_t *potential_opt_paths = malloc(sizeof(size_t)*num_hidden_states*(observation_length - 1));
    for(size_t step = 1; step < observation_length; ++step) {
        for(size_t state = 0; state < num_hidden_states; ++state) {
            double max_prob = -INFINITY;
            for(size_t previous_state = 0; previous_state < num_hidden_states; ++previous_state) {
               double prob = state_transistion_matrix[state + num_hidden_states*previous_state]
                   * opt_prob_to_state[previous_state]
                   * observation_matrix[state + num_hidden_states*observations[step]];
               if(prob > max_prob) {
                   max_prob = prob;
                   next_opt_prob_to_state[step] = max_prob;
                   potential_opt_paths[state + num_hidden_states*(step-1)] = previous_state;
               }
            }
        }
        double *temp = next_opt_prob_to_state;
        next_opt_prob_to_state = opt_prob_to_state;
        opt_prob_to_state = temp;
    }
    size_t opt_index = argmax(num_hidden_states, opt_prob_to_state);
    double opt_prob = opt_prob_to_state[opt_index];
    out_optimal_path[observation_length - 1] = opt_index;
    size_t index = opt_index;
    for(int i = observation_length - 2; i >= 0; --i) {
        out_optimal_path[i] = potential_opt_paths[index];
        index = potential_opt_paths[index];
    }

    free(next_opt_prob_to_state);
    free(potential_opt_paths);
    free(opt_prob_to_state);
    return opt_prob;
}

#endif
