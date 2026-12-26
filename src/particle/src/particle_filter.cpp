#include <random>
#include <algorithm>
#include <iostream>
#include <numeric>
#include <math.h> 
#include <sstream>
#include <string>
#include <iterator>
#include <cmath>
#include "particle/particle_filter.h"
using namespace std;

enum class InitializationType {
    RANDOM,
    INITIAL_GUESS
};

enum class DataAssociationMethod {
    NEAREST_NEIGHBOR,
    KDTREE_NEAREST_NEIGHBOR
};

enum class ResamplingMethod {
    MULTINOMIAL,
    STRATIFIED
};

InitializationType initializationType = InitializationType::INITIAL_GUESS;
DataAssociationMethod dataAssociationMethod = DataAssociationMethod::NEAREST_NEIGHBOR;
ResamplingMethod resamplingMethod = ResamplingMethod::STRATIFIED;

double regeneration_noise_std[3] = {
    initializationType == InitializationType::RANDOM ? 0.5 : 0.1,
    initializationType == InitializationType::RANDOM ? 0.5 : 0.1,
    0.5
}; // Standard deviation for the noise added to the regenerated particles

random_device rd;
mt19937 gen(rd());

//static default_random_engine gen;

/*
* TODO
* This function initialize randomly the particles
* Input:
*  std - noise that might be added to the position
*  nParticles - number of particles
*/
void ParticleFilter::init_random(double std[],int nParticles) {
    num_particles = nParticles;
    num_iterations = 0;
    uniform_real_distribution<double> dist_x(-6.0, 6.0); //random value between [-6.0,+6.0]
    uniform_real_distribution<double> dist_y(-8.0, 8.0); //random value between [-8.0,+8.0]
    uniform_real_distribution<double> dist_theta(0.0, 2*M_PI); //random value between [0°, 360°]

    for(int i=0;i<num_particles;i++){
        double sample_x = dist_x(gen);
        double sample_y = dist_y(gen);
        double sample_theta = dist_theta(gen);
        Particle p(sample_x, sample_y, sample_theta);
        p.weight = 1.0;
        particles.push_back(p);
        weights.push_back(1.0);
    }
    is_initialized=true;
}

/*
* TODO
* This function initialize the particles using an initial guess
* Input:
*  x,y,theta - position and orientation
*  std - noise that might be added to the position
*  nParticles - number of particles
*/ 
void ParticleFilter::init(double x, double y, double theta, double std[],int nParticles) {
    num_particles = nParticles;
    num_iterations = 0;
    uniform_real_distribution<double> dist_noise_x(-std[0], std[0]); //random value between [-noise.x,+noise.x]
    uniform_real_distribution<double> dist_noise_y(-std[1], std[1]);
    uniform_real_distribution<double> dist_noise_theta(-std[2], std[2]);

    for(int i=0;i<num_particles;i++){
        double sample_x = x + dist_noise_x(gen);
        //Guaranteeing that the particles are within the map limits
        if (sample_x < -8.5){
            sample_x = 8.5 + (sample_x + 8.5);
        } else if (sample_x > 8.5) {
            sample_x = -8.5 + (sample_x - 8.5);
        }
        double sample_y = y + dist_noise_y(gen);
        //Guaranteeing that the particles are within the map limits
        if (sample_y < -25.0){
            sample_y = 35.0 + (sample_y + 25.0);
        } else if (sample_y > 35.0) {
            sample_y = -25.0 + (sample_y - 35.0);
        }
        double sample_theta = std::fmod(theta + dist_noise_theta(gen), 2*M_PI);
        if (sample_theta < 0)
            sample_theta += 2*M_PI;
        Particle p(sample_x, sample_y, sample_theta);
        p.weight = 1.0;
        particles.push_back(p);
        weights.push_back(1.0);
    }
    is_initialized=true;
}

/*
* TODO
* The predict phase uses the state estimate from the previous timestep to produce an estimate of the state at the current timestep
* Input:
*  delta_t  - time elapsed beetween measurements
*  std_pos  - noise that might be added to the position
*  velocity - velocity of the vehicle
*  yaw_rate - current orientation
* Output:
*  Updated x,y,theta position
*/
void ParticleFilter::prediction(double delta_t, double std_pos[], double velocity, double yaw_rate) {
    normal_distribution<double> dist_x(0, std_pos[0]);
    normal_distribution<double> dist_y(0, std_pos[1]);
    normal_distribution<double> dist_theta(0, std_pos[2]);
    
    for(int i=0;i<num_particles;i++){
        double x,y,theta;
        if (fabs(yaw_rate) < 0.00001) {
            x = particles[i].x + velocity * delta_t * cos(particles[i].theta);
            y = particles[i].y + velocity * delta_t * sin(particles[i].theta);
            theta = particles[i].theta;
        }else{ 
            x = particles[i].x + velocity / yaw_rate * (sin(particles[i].theta + yaw_rate * delta_t) - sin(particles[i].theta));
            y = particles[i].y + velocity / yaw_rate * (cos(particles[i].theta) - cos(particles[i].theta + yaw_rate * delta_t));
            theta = particles[i].theta + yaw_rate * delta_t;
        }

        x = x + dist_x(gen);
        //Guaranteeing that the particles are within the map limits
        if (x < -8.5){
            x = 8.5 + (x + 8.5);
        } else if (x > 8.5) {
            x = -8.5 + (x - 8.5);
        }
        y = y + dist_y(gen);
        //Guaranteeing that the particles are within the map limits
        if (y < -25.0){
            y = 35.0 + (y + 25.0);
        }else if (y > 35.0){
            y = -25.0 + (y - 35.0);
        } 
        theta = std::fmod(theta + dist_theta(gen), 2*M_PI);
        if (theta < 0)
            theta += 2*M_PI;

        particles[i].x = x;
        particles[i].y = y;
        particles[i].theta = theta;
	}
}


/*
* TODO
* This function associates the landmarks from the MAP to the landmarks from the OBSERVATIONS
* Input:
*  mapLandmark   - landmarks of the map
*  observations  - observations of the car
* Output:
*  Associated observations to mapLandmarks (perform the association using the ids)
*/
void ParticleFilter::dataAssociation(std::vector<LandmarkObs> mapLandmark, std::vector<LandmarkObs>& observations, pcl::KdTreeFLANN<pcl::PointXY>& kdtree) {
    if(dataAssociationMethod == DataAssociationMethod::NEAREST_NEIGHBOR){
        for(int i=0;i<observations.size();i++){
            double min_dist = numeric_limits<double>::max();
            int map_id = -1;
            for(int j=0;j<mapLandmark.size();j++){
                double current_dist = dist(observations[i].x,observations[i].y,mapLandmark[j].x,mapLandmark[j].y);
                if(current_dist < min_dist){
                    min_dist = current_dist;
                    map_id = j;
                }
            }
            //Assign to observations[i].id the id of the landmark with the smallest euclidean distance
            observations[i].id = map_id;
        }
    } else if(dataAssociationMethod == DataAssociationMethod::KDTREE_NEAREST_NEIGHBOR){  //Euclidean distance based association using KDTree data structure
        for(int i=0;i<observations.size();i++){
            pcl::PointXY searchPoint;
            searchPoint.x = observations[i].x;
            searchPoint.y = observations[i].y;

            std::vector<int> pointIdxNKNSearch(1);
            std::vector<float> pointNKNSquaredDistance(1);

            if (kdtree.nearestKSearch(searchPoint, 1, pointIdxNKNSearch, pointNKNSquaredDistance) > 0) {
                observations[i].id = pointIdxNKNSearch[0];
            }
        }  
    }

}

/*
* TODO
* This function transform a local (vehicle) observation into a global (map) coordinates
* Input:
*  observation   - A single landmark observation
*  p             - A single particle
* Output:
*  local         - transformation of the observation from local coordinates to global
*/
LandmarkObs transformation(LandmarkObs observation, Particle p){
    LandmarkObs global;
    
    global.id = observation.id;
    global.x = observation.x * cos(p.theta) - observation.y * sin(p.theta) + p.x; 
    global.y = observation.x * sin(p.theta) + observation.y * cos(p.theta) + p.y;

    return global;
}

/*
* TODO
* This function updates the weights of each particle
* Input:
*  std_landmark   - Sensor noise
*  observations   - Sensor measurements
*  map_landmarks  - Map with the landmarks
* Output:
*  Updated particle's weight (particles[i].weight *= w)
*/
void ParticleFilter::updateWeights(double std_landmark[], 
		std::vector<LandmarkObs> observations, Map map_landmarks) {

    //Create a vector that stores tha map (this part can be improved)
    std::vector<LandmarkObs> mapLandmark;
    for(int j=0;j<map_landmarks.landmark_list.size();j++){
        mapLandmark.push_back(LandmarkObs{map_landmarks.landmark_list[j].id_i,map_landmarks.landmark_list[j].x_f,map_landmarks.landmark_list[j].y_f});
    }

    //Create a KDTree from the map landmarks
    pcl::PointCloud<pcl::PointXY>::Ptr landmarks_cloud(new pcl::PointCloud<pcl::PointXY>);
    for(int j=0;j<mapLandmark.size();j++){
            pcl::PointXY pt;
            pt.x = mapLandmark[j].x;
            pt.y = mapLandmark[j].y;
            landmarks_cloud->points.push_back(pt);
    }
    landmarks_cloud->width = landmarks_cloud->points.size();
    landmarks_cloud->height = 1;
    landmarks_cloud->is_dense = true;
    pcl::KdTreeFLANN<pcl::PointXY> kdtree;
    kdtree.setInputCloud(landmarks_cloud);
    
    for(int i=0;i<particles.size();i++){
        // Before applying the association we have to transform the observations in the global coordinates
        std::vector<LandmarkObs> transformed_observations;
        for(int j=0;j<observations.size();j++){
            transformed_observations.push_back(transformation(observations[j],particles[i]));
        }

        //Perform the data association (associate the landmarks to the observations)
        dataAssociation(mapLandmark, transformed_observations, kdtree);

        particles[i].log_weight = 0.0;
        // Compute the probability
		//The particles final weight can be represented as the product of each measurement’s Multivariate-Gaussian probability density (or the sum of the log of the probabilities)
		//We compute basically the distance between the observed landmarks and the landmarks in range from the position of the particle
        for(int k=0;k<transformed_observations.size();k++){
            double obs_x,obs_y,l_x,l_y;
            obs_x = transformed_observations[k].x;
            obs_y = transformed_observations[k].y;
            //get the associated landmark
            l_x = mapLandmark[transformed_observations[k].id].x;
            l_y = mapLandmark[transformed_observations[k].id].y;
        	
			// How likely a set of landmarks measurements are, given a prediction state of the car 
            // Log probabilities are used to avoid numerical underflow
            double w = log(exp(-( pow(l_x-obs_x,2)/(2*pow(std_landmark[0],2)) + pow(l_y-obs_y,2)/(2*pow(std_landmark[1],2)) ) ) / ( 2*M_PI*std_landmark[0]*std_landmark[1] ));
            particles[i].log_weight += w;
        }
    }
    double max_log_weight = numeric_limits<double>::lowest();
    double sum_weights = 0.0;
    for(int i=0;i<particles.size();i++){
        if(particles[i].log_weight > max_log_weight){
            max_log_weight = particles[i].log_weight;
        }
    }
    //Convert the log weight to weight (use the max_log_weight to avoid numerical underflow)
    for(int i=0;i<particles.size();i++){
        particles[i].weight = exp(particles[i].log_weight - max_log_weight);
        sum_weights += particles[i].weight;
    }
    //Normalize the weights
    for(int i=0;i<particles.size();i++){
        particles[i].weight /= sum_weights;
        weights[i] = particles[i].weight;
    }
}

/*
* TODO
* This function resamples the set of particles by repopulating the particles using the weight as metric
*/
void ParticleFilter::resample() {
    
    uniform_int_distribution<int> dist_particles(0,num_particles-1);
    double beta  = 0.0;
    vector<double> weights;
    int index = dist_particles(gen);
    vector<Particle> new_particles;

    for(int i=0;i<num_particles;i++)
        weights.push_back(particles[i].weight);
																
    float max_w = *max_element(weights.begin(), weights.end());
    uniform_real_distribution<double> uni_dist(0.0, max_w * 2.0);

    if(resamplingMethod == ResamplingMethod::MULTINOMIAL){ //Resampling wheel algorithm
        for(int i=0;i<num_particles;i++){
            beta += uni_dist(gen);
            while(beta > weights[index]){
                beta -= weights[index];
                index = (index + 1) % num_particles;
            }
            new_particles.push_back(particles[index]);
        }
    } else if(resamplingMethod == ResamplingMethod::STRATIFIED){ //Stratified resampling algorithm
        vector<double> cumulative(num_particles);
        cumulative[0] = particles[0].weight;

        for (int i = 1; i < num_particles; i++){
            cumulative[i] = cumulative[i-1] + particles[i].weight;
        }

        int j = 0;

        for (int i = 0; i < num_particles; i++){
            uniform_real_distribution<double> uni_dist(
                (double)i / num_particles,
                (double)(i + 1) / num_particles
            );

            double u = uni_dist(gen);

            while (u > cumulative[j])
                j++;

            new_particles.push_back(particles[j]);
        }
    }
    

    //Regenerate a subset of the resampled particles in order to avoid particle degeneracy
    int num_regenerated_particles = num_particles * 0.05; //Regenerate 5% of the particles
    uniform_int_distribution<int> dist_best_particles(0,num_regenerated_particles-1);
    
    normal_distribution<double> dist_noise_x(0, regeneration_noise_std[0]);
    normal_distribution<double> dist_noise_y(0, regeneration_noise_std[1]);
    normal_distribution<double> dist_noise_theta(0, regeneration_noise_std[2]);
    
    std::vector<Particle> best_particles = new_particles;
    std::sort(best_particles.begin(), best_particles.end(), [](const Particle& a, const Particle& b) {
        return a.weight > b.weight;
    });

    for(int i=0;i<num_regenerated_particles;i++){
        int random_index = dist_best_particles(gen);
        Particle p = best_particles[random_index];
        p.x = p.x + dist_noise_x(gen) / 2.0;
        //Guaranteeing that the particles are within the map limits
        if (p.x < -8.5){
            p.x = 8.5 + (p.x + 8.5);
        } else if (p.x > 8.5) {
            p.x = -8.5 + (p.x - 8.5);
        }
        p.y = p.y + dist_noise_y(gen) / 2.0;
        //Guaranteeing that the particles are within the map limits
        if (p.y < -25.0){
            p.y = 35.0 + (p.y + 25.0);
        }else if (p.y > 35.0){
            p.y = -25.0 + (p.y - 35.0); 
        }
        p.theta = std::fmod(p.theta + dist_noise_theta(gen), 2*M_PI);
        if (p.theta < 0)
            p.theta += 2*M_PI;
        p.weight -= 0.001; //decrese the weight of the regenerated particle to avoid it is picked as the best particle
        
        new_particles[i] = p;
    }
    particles = new_particles;

    //Adapting the number of particles after a certain number of iterations to improve performance (random initialization only)
    if(num_iterations == 20 && initializationType == InitializationType::RANDOM){
        num_particles = 3000;
        particles.resize(num_particles);
        weights.resize(num_particles);
        for(int i=0;i<num_particles;i++){
            particles[i] = new_particles[i];
            weights[i] = particles[i].weight;
        }
        //We don't want too much sparse particles after convergence
        regeneration_noise_std[0] = 0.1;
        regeneration_noise_std[1] = 0.1;
    }
    num_iterations++;
} 


