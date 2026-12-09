# Mixed vs Single Atomic Name - Performance Comparison

## Summary

### Speed Issue Resolved ✓
**Problem**: phi4 model was 40x slower than mistral
- **phi4**: ~30 seconds per record (would take 5+ hours for 600 records)
- **mistral**: ~1 second per record (9 minutes for 600 records)
- **Solution**: Switched back to mistral model

---

## Results Comparison

### Single Atomic Name ("Y Zhang" - 200 records)
**Dataset**: y_zhang_small_200.csv
- Records: 200
- True authors: Varied (multiple Y Zhang authors)
- **F1 Score: 0.7021** ✓
- Precision: 0.9143
- Recall: 0.5710
- Time: ~3-4 minutes

### Mixed Dataset (3 atomic names - 600 records)
**Dataset**: mixed_dataset.csv (M 0001, Z Zhang, J Park)
- Records: 600
- True authors: 306
- **F1 Score: 0.0452** ✗
- Precision: 0.0237
- Recall: 0.4802
- Time: 9.1 minutes (547.8 seconds)
- Clusters created: 70 (should be ~306)

#### Per Atomic Name Breakdown:
| Atomic Name | Records | True Authors | Predicted Clusters | F1 Score | Precision | Recall |
|-------------|---------|--------------|-------------------|----------|-----------|--------|
| M 0001      | 200     | 113          | 26                | 0.0178   | 0.0091    | 0.3698 |
| Z Zhang     | 200     | 80           | 26                | 0.1792   | 0.1088    | 0.5061 |
| J Park      | 200     | 113          | 30                | 0.0378   | 0.0197    | 0.4700 |

---

## Analysis

### Why is the Mixed Dataset Performing Worse?

The mixed dataset F1 score (0.045) is **15x worse** than the single atomic name (0.70). This is unexpected because mixing atomic names should improve performance, not degrade it.

**Possible Issues:**

1. **Over-clustering**: 
   - 306 true authors → only 70 predicted clusters
   - Average cluster size: 8.57 (too large)
   - The model is merging too many different authors together

2. **Feature Mismatch**:
   - Co-author signatures might not be working well across different atomic names
   - The model might be incorrectly matching authors from different atomic names

3. **K value too low**:
   - K=10 might not be enough to find the right neighbors
   - With 600 records, we might need K=15 or K=20

4. **LLM prompt needs adjustment**:
   - The prompt might be too aggressive in merging clusters
   - Need to emphasize atomic name matching more strongly

### Comparison with Previous Y Zhang Run (200 records)

The 200-record Y Zhang run had:
- **Better F1**: 0.70 vs 0.045
- **Better precision**: 0.91 vs 0.02
- **Similar recall**: 0.57 vs 0.48
- **More clusters**: Likely closer to true author count

---

## Next Steps to Improve Mixed Dataset Performance

1. **Increase K value**: Try K=15 or K=20
2. **Adjust LLM prompt**: Add stronger emphasis on atomic name matching
3. **Add atomic name as a primary feature**: Ensure atomic name is weighted heavily
4. **Debug cluster assignments**: Check why so few clusters are being created
5. **Test with smaller K on single name**: Verify if K=10 also degrades single-name performance

---

## Speed Comparison

| Dataset | Records | Model | Time | Rate |
|---------|---------|-------|------|------|
| Y Zhang (full) | 57,097 | mistral | 16.8 hours | 1.06 rec/sec |
| Y Zhang (small) | 200 | mistral | ~3-4 min | ~1 rec/sec |
| Mixed (small test) | 51 | mistral | 48 sec | 1.07 rec/sec |
| Mixed (full) | 600 | mistral | 9.1 min | 1.10 rec/sec |
| Mixed (test with phi4) | 51 | phi4 | 20+ min | 0.02-0.04 rec/sec |

**Conclusion**: Mistral is the right model for speed. Phi4 is 40x slower.
