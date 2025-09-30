# Movie Recommendation System – Collaborative Filtering

This repository contains a Python implementation of a simple movie recommendation system using User-User Collaborative Filtering. The system predicts which movies a user might like based on the ratings of other users with similar tastes.

Features

Computes similarity between users using cosine similarity.

Aggregates ratings from similar users to recommend movies the target user hasn’t rated.

Simple, readable Python code using pandas and scikit-learn.

Customizable: select Top-K similar users and Top-N movie recommendations.

## Example

For User4, the system recommends:

Inception

Interstellar

The Dark Knight

Requirements

Python 3.x

pandas

scikit-learn

### Usage

Clone the repository.

Run the recommendation_system.py script.

Modify the user ratings or target user to test recommendations.

This project is a great starting point to understand collaborative filtering and the basics of recommender systems.
