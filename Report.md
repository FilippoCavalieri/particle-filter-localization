# Report
## Implementation notes
To mitigate particles degeneracy, a regeneration stage was added to the `resample()` method, where a small portion of particles is randomly reinitialized to maintain diversity in the particle set. Log likelihoods were used instead of standard likelihoods to prevent numerical underflow and avoid weights collapsing to zero when multiplying many small probabilities.   

## First scenario
The first scenario features a particle filter algorithm whose particles are sampled from an initial guess, configured through a very noisy motion model. The nearest neighbor algorithm was used to determine the associations between observations and map landmarks, while the stratified resampling algorithm was applied to resample particles. The latter was picked over the multinomial resampling technique as it has better performances, in terms of execution time and fairness, since it guarantees a uniform picking from the sample space, partitioning it in N equal strata, where N is the number of particles, and drawing from each stratum through a uniform distribution. The number of particles is 3000.

![](plots/figure_ig_nn_stratified_motion1.png)

On the whole, the filter is able to localize the forklift along its path, however, due to the motion model's high noise, it struggles to converge, which means there is a significant difference between the best particles that the filter picks at each iteration, eventually producing the fat path shown in the first plot.

## Second scenario
The particle filter setup in the second scenario is basically the same of the first one, except that the motion model's noise was reduced to lower values (0.02 for position and heading).

![](plots/figure_ig_nn_stratified.png)

Here, the particle filter is able to pinpoint localize the forklift, both globally and locally. The outcomes are excellent, except for the top-right area of the map. Reducing the number of particles to 1000, the localization is still great, while the execution time improves.

## Third scenario
The third scenario features a randomly initialized particle filter: the particles are not drawn by an initial guess (a GPS measurement), as in the previous scenarios, instead they are randomly sampled within the warehouse bounds. Since we are considering a larger area, we need a higher number of particles, let's say 10000, in order to accurately represent each combination of position and heading. However, after the filter discovers the true forklift's state through observations, we don't need 10000 particles anymore, they would just be useless and expensive, so we can reduce the number of particles in order to get a faster algorithm (adaptive particle filter).
Note: the random initialization takes into account just a portion of the warehouse area, since if the entire warehouse area is considered, the filter may converge to an incorrect pose because several regions exhibit landmark symmetry, meaning that different locations produce similar observation patterns.

![](plots/figure_ran_nn_stratified.png)

The first plot demonstrates how the filter performance is still great, regardless of the random initialization. The third plot shows how the execution time decreases as the number of particles is reduced.



