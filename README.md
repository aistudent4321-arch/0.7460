Approach Used
We implemented a memory-based collaborative filtering model using:
🔥 Item-to-Item Co-occurrence with Normalization

⚙️ Model Type
Model Category: Collaborative Filtering
Technique: Item-based Co-occurrence
Enhancement: Normalized Co-occurrence (Frequency Scaling)

Data Processing
1. Basket Construction
Transactions are grouped into baskets:
baskets = train.groupby('transaction_id')['item_id'].apply(list)
Each basket represents a full customer order

2. Item Popularity
We compute how often each item appears:
item_pop = train['item_id'].value_counts()
Used for:
fallback recommendations
ranking completion

Core Algorithm: Co-occurrence Matrix
We compute relationships between items based on how often they appear together in the same basket.
💡 Normalized Co-occurrence
Instead of raw counts, we use:
score=1/(basket size×item popularity)
co_matrix[item][other] += 1 / (size * item_pop[item])
🎯 Why normalization?
Reduces bias toward very popular items
Gives more importance to meaningful associations
Similar idea to TF-IDF / Lift in Data Mining

Prediction Strategy
For each test instance:
1. Extract current basket
items = basket.split('|')

2. Score candidate items
For each item in the basket:
scores[other] += count * (5 + len(items))
💡 Explanation:
count: strength of co-occurrence
(5 + len(items)):
larger baskets → stronger signal
adaptive weighting

3. Remove already selected items
scores.pop(item, None)

4. Ranking
Items are sorted by score:
ranked = [i for i, _ in scores.most_common()]

5. Fill Top-10
If predictions are fewer than 10:
ranked + top_items
Ensures:
always 10 predictions
no duplicates
valid output format

Evaluation Metric
NDCG@10 (Normalized Discounted Cumulative Gain)
Rewards correct predictions at higher ranks
Rank 1 = highest importance
Used in real systems like search/recommendations
🏆 Final Performance
Metric	Score
NDCG@10	0.7460
💡 Key Insights
Co-occurrence is a strong baseline for recommendation tasks
Normalization significantly improves performance
Ranking strategy has a major impact on NDCG
Over-tuning can degrade performance
🚀 Possible Improvements

Future work could include:

Matrix Factorization (SVD, ALS)
Neural embeddings (Word2Vec-style for items)
Sequence models (RNN / Transformer)
Context-aware features (meal period, time)
📌 Conclusion

This project demonstrates that:

🔥 Simple, well-tuned data mining techniques can achieve strong performance without complex models
