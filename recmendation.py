
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Sample User-Movie Ratings Data
# -----------------------------
ratings_data = {
    "Inception":      [5, 4, 0, 0, 3],
    "Interstellar":   [4, 0, 5, 0, 4],
    "The Dark Knight":[5, 5, 4, 0, 0],
    "Titanic":        [0, 3, 0, 4, 2],
    "Avatar":         [0, 4, 0, 3, 5]
}
user_labels = ["User1", "User2", "User3", "User4", "User5"]

ratings_df = pd.DataFrame(ratings_data, index=user_labels)

# -----------------------------
# Step 1: Compute User Similarity
# -----------------------------
# Fill missing values with 0 to avoid NaN issues
user_matrix = ratings_df.fillna(0)
similarity_matrix = cosine_similarity(user_matrix)

# Put similarity scores in DataFrame for easy lookup
user_similarity_df = pd.DataFrame(similarity_matrix, index=user_labels, columns=user_labels)

# -----------------------------
# Step 2: Recommendation Function
# -----------------------------
def recommend_movies(target_user, top_k_users=2, top_n_items=3):
    """
    Recommend movies to a target user using collaborative filtering.
    Args:
        target_user (str): user ID for whom to recommend
        top_k_users (int): how many similar users to consider
        top_n_items (int): how many movie suggestions to return
    """
    # Sort similar users (excluding the user itself)
    similar_users = user_similarity_df[target_user].drop(target_user).sort_values(ascending=False)
    top_similar_users = similar_users.head(top_k_users).index
    
    # Collect movies rated by these similar users
    candidate_items = pd.Series(dtype=float)
    
    for user in top_similar_users:
        # Movies that the target user has not rated
        unrated = ratings_df.loc[user][ratings_df.loc[target_user] == 0]
        candidate_items = candidate_items.add(unrated, fill_value=0)
    
    # Sort recommended movies by highest aggregated score
    recommendations = candidate_items.sort_values(ascending=False).head(top_n_items)
    return recommendations

# -----------------------------
# Example: Get Recommendations
# -----------------------------
user_to_recommend = "User4"
print(f"🎯 Recommendations for {user_to_recommend}:")
print(recommend_movies(user_to_recommend))
