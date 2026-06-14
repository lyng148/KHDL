# Recommendation Models Evaluation Report

## 1. Overview
This report provides a comprehensive comparison of all recommendation models evaluated in the pipeline.

### Executive Summary
- **Best overall ranking model (NDCG@50):** `svd` with a score of 0.0982.
- **Best recall model (Recall@50):** `svd` with a score of 0.3026.

## 2. Quantitative Comparison Table
The following table presents the full metrics across different cutoff points (K).

model,recall@10,ndcg@10,mrr@10,coverage@10,recall@20,ndcg@20,mrr@20,coverage@20,recall@50,ndcg@50,mrr@50,coverage@50,recall@100,ndcg@100,mrr@100,coverage@100
als,0.08576351222002425,0.041897181493364986,0.028748203384474206,3102,0.14912896432901537,0.05777100564748078,0.033027638868805324,3512,0.284729755599515,0.08456967727226912,0.03728497707710477,4123,0.4252440814242869,0.1073204326107608,0.0392766421404236,4651
itemcf,0.10784251164571501,0.055664530029009195,0.040013527160167456,2127,0.16897453895730968,0.07104353627460434,0.04419357794248123,2909,0.2843468827771042,0.09383087623534843,0.04780811835423987,4226,0.4062918767149512,0.11357065387673523,0.04953452559713679,5341
popularity,0.049071533405653754,0.026425803912316952,0.019526564587505176,41,0.08333865101142238,0.03486824941294989,0.02172856442975491,65,0.13579222768170507,0.045351864118071704,0.02344318138093954,118,0.20528364494926934,0.05650403596281451,0.02438950702817235,195
svd,0.10950162720949524,0.05652493183869181,0.04064754632204061,856,0.17420713419692427,0.07281125815984817,0.045077942014238336,1106,0.30259715397868675,0.09817623503966445,0.049105584184743395,1617,0.4276689426328888,0.11842383079061874,0.05087747284484518,2232


## 3. Visual Analysis
Please refer to the following generated charts in this directory:
- `model_comparison_bar_plot.png`: Direct comparison of top models at K=50.
- `model_comparison_radar.png`: **[NEW]** Multidimensional polygon comparison across Normalized Recall, NDCG, MRR, and Coverage.
- `accuracy_vs_diversity_bubble.png`: **[NEW]** Scatter plot demonstrating the trade-off between recommending popular relevant items and diverse niche items.
- `recall_trend_plot.png`: Line chart showing how Recall scales as K increases (10 to 100).
- `ndcg_trend_plot.png`: Line chart showing how ranking quality (NDCG) behaves across different K values.

## 4. Relative Improvement over Baseline
Comparing all models against the fundamental Popularity baseline (percentage improvement):

model,recall@10,ndcg@10,mrr@10,coverage@10,recall@20,ndcg@20,mrr@20,coverage@20,recall@50,ndcg@50,mrr@50,coverage@50,recall@100,ndcg@100,mrr@100,coverage@100
als,+74.77%,+58.55%,+47.23%,+7465.85%,+78.94%,+65.68%,+52.00%,+5303.08%,+109.68%,+86.47%,+59.04%,+3394.07%,+107.15%,+89.93%,+61.04%,+2285.13%
itemcf,+119.77%,+110.64%,+104.92%,+5087.80%,+102.76%,+103.75%,+103.39%,+4375.38%,+109.40%,+106.90%,+103.93%,+3481.36%,+97.92%,+101.00%,+103.10%,+2638.97%
popularity,+0.00%,+0.00%,+0.00%,+0.00%,+0.00%,+0.00%,+0.00%,+0.00%,+0.00%,+0.00%,+0.00%,+0.00%,+0.00%,+0.00%,+0.00%,+0.00%
svd,+123.15%,+113.90%,+108.17%,+1987.80%,+109.04%,+108.82%,+107.46%,+1601.54%,+122.84%,+116.48%,+109.47%,+1270.34%,+108.33%,+109.58%,+108.60%,+1044.62%


## 5. Conclusion & Insights
1. **Tree-based re-ranking** typically provides the highest performance improvements due to complex feature interactions.
2. **Matrix Factorization** (ALS/SVD) provides strong collaborative signals but differs widely in item coverage compared to ItemCF.
3. **Accuracy vs. Diversity Trade-off**: High scoring models might occasionally suffer from low coverage (popularity bias). Using the bubble chart helps determine the most balanced model.
