# Graph Report - AND-script  (2026-12-11)

## Corpus Check
- 203 files · ~293,675 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 55 file(s) not represented in the graph (top: .csv 46, (none) 4, .pptx 2)
- WARNING: 55 of 258 files seen (21%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 2046 nodes · 4601 edges · 133 communities (92 shown, 41 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 200 edges (avg confidence: 0.88)
- Token cost: 663,251 input · 0 output

## Community Hubs (Navigation)
- MIND Model Imports
- Pairwise PRF Eval Utils
- LLM Post-merge Pipeline
- Wu Disambiguator WhoIsWho
- MuseScorer Improved
- ChatGLM Core Model
- WhoIsWho Feature Deps
- WhoIsWho Data Pipeline
- Name Matching Tools
- ChatGLM3 Generation
- Wu Similarity Graph
- ChatGLM4 Generation
- ChatGLM Config
- Poster and Comparison Charts
- AND Baseline Common
- Replica Ollama Runner
- MuseScorer Mixed FAISS
- MuseScorer Baseline
- LLM on Baselines Runner
- Graph Model Batching
- SND Training Metapaths
- Method Comparison Script
- MuseScorer Disambiguation
- Graph Pair Dataloader
- Phi4 Partial Analysis
- Benchmark Runner Handoff
- LightGBM Pairwise Baseline
- Citation Fetching
- RND Cell Classifier
- Post-merge Study Design
- FAISS Eval Scripts
- Poster Content
- ChatGLM4 Transformer
- Threshold Merge Baseline
- BOND Diagram
- ChatGLM IND Model
- SPECTER2 HAC Baseline
- IND Trainer Loop
- Semantic Scholar Fetcher
- Training Arguments
- ChatGLM Transformer Blocks
- Word2Vec SND Features
- Ad-hoc RND Features
- ChatGLM4 Classifier
- BOND Data Loading
- WhoIsWho Baseline Docs
- Reference Smoke Results
- Llama IND Model
- Ollama Replica Judge
- REU Abstract
- BOND Attention GNN
- MIND Architecture Diagram
- Llama Rotary Embeddings
- Qwen2 IND Model
- Bootstrap CI Metrics
- Replica Judge
- ChatGLM3 Classifier
- ChatGLM3 Prefix Encoder
- ChatGLM Prefix Encoder
- Llama Classifier
- Qwen2 Rotary Attention
- Qwen2 Classifier
- GLM IND Model
- Feature Generation
- Mixed Run Logs
- Professor README Methods
- F1 Figure
- Precision-Recall Figure
- SND Preprocessing
- Llama Rotary Apply
- OAG-BERT Features
- LLM Cost Benchmark
- Clustering Evaluation
- Llama Decoder Layer
- Qwen2 Decoder Layer
- MIND Paper and Deps
- Llama 3.2 Cascade Results
- DBLP v18 Index Stream
- Llama Attention
- Qwen2 Attention
- DBLP Subset Creation
- Final Performance Analysis
- Macro F1 Chart
- Post-merge Study Runner
- IND Model Forward
- GLM Trainer Metrics
- Ablation Figure
- F1 Preview Figure
- One-Slide Preview
- Replica Test Wrapper
- BOND Ensemble Trainer
- ChatGLM4 Rotary
- ChatGLM4 Attention
- Llama Causal LM
- Qwen2 Causal LM
- Graph Dump
- Kernel Pooling
- WhoIsWho Pipeline Diagram
- WhoIsWho Data Download
- Pipeline Figure
- Mixed Dataset Creation
- Ollama Agent
- REU Symposium Form
- WhoIsWho Toolkit Modules
- Cluster Count Figure
- Problem Figure
- IND Training Callback
- ChatGLM3 Transformer
- ChatGLM Transformer
- Supervised Pair Judges
- Qwen2 Rotary Embedding
- Multimodal Tokenizer Resize
- Predict Tokenizer Resize
- Train Tokenizer Resize
- Bootstrap CI Evaluation
- SPECTER2 Baseline Docs
- Cosine MLP
- MIND Eval Script
- MIND Reproduce Script
- MIND Stage 1
- MIND Stage 2
- MIND Stage 3
- Graphify Usage Note
- Max-20-Pairs Ablation

## God Nodes (most connected - your core abstractions)
1. `ChatGLMConfig` - 67 edges
2. `load_json()` - 35 edges
3. `save_json()` - 27 edges
4. `version2path()` - 24 edges
5. `run_improved_musescorer()` - 21 edges
6. `Poster: Selective LLM Judgment for Author Name Disambiguation` - 20 edges
7. `LlamaModelForIND` - 19 edges
8. `run()` - 19 edges
9. `GLMModelforIND` - 18 edges
10. `Qwen2ModelForIND` - 18 edges

## Surprising Connections (you probably didn't know these)
- `whoiswho_wu_cit_run.csv (Wu graph + citation index, F1 0.6325)` --semantically_similar_to--> `W1 Wu graph + citations`  [INFERRED] [semantically similar]
  reference/README.md → results/results/postmerge_study/summary.md
- `whoiswho_after_llm_smart_v2.csv (Wu + LLM post-merge smart v2, F1 0.6977)` --semantically_similar_to--> `P1 LLM post-merge on W1 (llama3.3, dual, max50)`  [INFERRED] [semantically similar]
  reference/README.md → results/results/postmerge_study/summary.md
- `Post-merge study smoke summary (1157 records)` --semantically_similar_to--> `Full post-merge study summary (74117 records, global micro)`  [INFERRED] [semantically similar]
  reference/postmerge_study_smoke/summary.md → results/results/postmerge_study/summary.md
- `Selective LLM post-merge judge` --semantically_similar_to--> `LLM as Plug-in Judge`  [INFERRED] [semantically similar]
  reu_symposium/REU_Poster_Abstract_Draft.txt → reu_symposium/Selective_LLM_Judgment_Author_Name_Disambiguation_Poster.pdf
- `Chen et al. 2023 WhoIsWho Benchmark (KDD)` --semantically_similar_to--> `Chen et al. 2023 Web-Scale Academic Name Disambiguation (KDD)`  [INFERRED] [semantically similar]
  README.md → WhoIsWho/README.md

## Import Cycles
- 2-file cycle: `WhoIsWho/whoiswho/dataset/__init__.py -> WhoIsWho/whoiswho/dataset/data_process.py -> WhoIsWho/whoiswho/dataset/__init__.py`

## Hyperedges (group relationships)
- **Methods compared on official macro F1 (W1, R1, T1, P1, S2, U2, SND)** — readme_w1_wu_graph_citations, readme_r1_accept_all_merge, readme_t1_score_threshold_judge, readme_p1_llama33_judge, readme_s2_lightgbm_pairwise, readme_u2_specter2_hac, readme_snd_official_train_only [EXTRACTED 1.00]
- **Same gated candidate pairs isolate LLM judgment** — readme_p1_llama33_judge, readme_r1_accept_all_merge, readme_t1_score_threshold_judge, llm_on_baselines_readme_accept_all_rule_control, postmerge_study_readme_dual_signal_gating [INFERRED 0.85]
- **Post-merge ablations (A1, A2, A3, P0)** — postmerge_study_readme_a1_no_dual_signal, postmerge_study_readme_a2_mistral, postmerge_study_readme_a3_max20_pairs, postmerge_study_readme_p0_llm_on_w0 [EXTRACTED 1.00]
- **Same-candidate-pair merge judges compared on W1 (rule, threshold, LLM)** — results_results_postmerge_study_summary_r1_rule_merge, results_results_extended_baselines_evaluation_summary_macro_t1, results_results_postmerge_study_summary_p1_llm_on_w1, results_results_postmerge_study_summary_w1_wu_citations [EXTRACTED 1.00]
- **Classical AND baselines (SPECTER2, supervised classifiers, SND)** — results_results_extended_baselines_evaluation_summary_macro_u2, results_results_extended_baselines_evaluation_summary_macro_s1, results_results_extended_baselines_evaluation_summary_macro_s2, results_results_extended_baselines_evaluation_summary_macro_snd [EXTRACTED 1.00]
- **Local LLM resource/behavior failures** — phi4_analysis_report_phi4_instability, results_llm_on_baselines_medium_llama32_analysis_llama33_memory_limit, results_llm_on_baselines_medium_llama32_analysis_llama32_all_no [INFERRED 0.75]
- **Selective LLM Post-Merge Pipeline (Graph, Gate, Judge, Merge)** — reu_symposium_selective_llm_judgment_author_name_disambiguation_poster_w1_wu_graph, reu_symposium_selective_llm_judgment_author_name_disambiguation_poster_dual_signal_gating, reu_symposium_selective_llm_judgment_author_name_disambiguation_poster_llama_3_3_judge, reu_symposium_selective_llm_judgment_author_name_disambiguation_poster_selective_merge [EXTRACTED 1.00]
- **AND Baseline Comparison Systems** — reu_symposium_reu_poster_abstract_draft_wu_graph_baseline, reu_symposium_reu_poster_abstract_draft_rule_based_merging, reu_symposium_reu_poster_abstract_draft_tuned_threshold_judge, reu_symposium_reu_poster_abstract_draft_specter2, reu_symposium_reu_poster_abstract_draft_lightgbm, reu_symposium_reu_poster_abstract_draft_snd_pipeline [EXTRACTED 1.00]
- **BOND end-to-end pipeline** — whoiswho_bond_bond_multi_relational_graph, whoiswho_bond_bond_gat_encoder, whoiswho_bond_bond_node_embedding, whoiswho_bond_bond_fc_inner_product_head, whoiswho_bond_bond_dbscan, whoiswho_bond_bond_graph_reconstruction, whoiswho_bond_bond_joint_loss [EXTRACTED 1.00]
- **Multi-task loss (L_cluster + L_recon -> L)** — whoiswho_bond_bond_cluster_loss, whoiswho_bond_bond_recon_loss, whoiswho_bond_bond_joint_loss [EXTRACTED 1.00]
- **Per-paper multimodal token triple fed to LLM** — whoiswho_mind_assets_model_graph_token, whoiswho_mind_assets_model_text_token, whoiswho_mind_assets_model_key_info, whoiswho_mind_assets_model_llm [EXTRACTED 1.00]
- **WhoIsWho toolkit pipeline stages** — whoiswho_whoiswho_pipeline_whoiswho_benchmark, whoiswho_whoiswho_pipeline_whoiswho_data_loader, whoiswho_whoiswho_pipeline_feature_creation, whoiswho_whoiswho_pipeline_model_construction, whoiswho_whoiswho_pipeline_custom_ml_model, whoiswho_whoiswho_pipeline_whoiswho_evaluator, whoiswho_whoiswho_pipeline_whoiswho_leaderboard [EXTRACTED 1.00]
- **Ablation variants of the P1 pipeline** — reu_symposium_fig_ablation_p1_llama33_dual_50_pairs, reu_symposium_fig_ablation_a1_no_dual_signal, reu_symposium_fig_ablation_a2_mistral, reu_symposium_fig_ablation_a3_max_20_pairs [EXTRACTED 1.00]
- **Stronger bases still waiting for the LLM judge** — reu_symposium_fig_f1_s2_lightgbm, reu_symposium_fig_f1_u2_specter2, reu_symposium_fig_f1_snd, reu_symposium_fig_f1_llm_plug_in_judge [EXTRACTED 1.00]
- **Same judge on Wu (post-processing comparison)** — reu_symposium_fig_f1_preview_w1_wu_graph, reu_symposium_fig_f1_preview_r1_rule_merge, reu_symposium_fig_f1_preview_t1_threshold, reu_symposium_fig_f1_preview_p1_llm_on_w1 [EXTRACTED 1.00]
- **Stronger bases, LLM not run yet** — reu_symposium_fig_f1_preview_s2_lightgbm, reu_symposium_fig_f1_preview_u2_specter2, reu_symposium_fig_f1_preview_snd [EXTRACTED 1.00]
- **Selective LLM post-merge pipeline stages** — reu_symposium_fig_pipeline_wu_graph_w1, reu_symposium_fig_pipeline_dual_signal_gating, reu_symposium_fig_pipeline_llama_3_3_judge, reu_symposium_fig_pipeline_selective_merge_p1 [EXTRACTED 1.00]
- **AND methods compared on Wu precision/recall** — reu_symposium_fig_pr_w1, reu_symposium_fig_pr_r1, reu_symposium_fig_pr_t1, reu_symposium_fig_pr_p1, reu_symposium_fig_pr_s2, reu_symposium_fig_pr_u2, reu_symposium_fig_pr_snd [EXTRACTED 1.00]
- **LLM-judged cluster merge flow** — reu_symposium_fig_problem_w1_clusters, reu_symposium_fig_problem_llm_judge, reu_symposium_fig_problem_cluster_merge [EXTRACTED 1.00]
- **Heuristic baselines (grey bars, below LLM judge line)** — reu_symposium_macro_f1_results_w1_wu_graph, reu_symposium_macro_f1_results_r1_rule_merge, reu_symposium_macro_f1_results_t1_threshold [INFERRED 0.75]

## Communities (133 total, 41 thin omitted)

### Community 0 - "MIND Model Imports"
Cohesion: 0.06
Nodes (8): _get_unpad_data(), _expand_mask(), _get_unpad_data(), _make_causal_mask(), _get_unpad_data(), bertSimiMlp, eucMlp, strMlp

### Community 1 - "Pairwise PRF Eval Utils"
Cohesion: 0.08
Nodes (35): main(), pairwise_prf(), MatchName(), cleaning_name(), get_pin_yin(), hash_matching(), is_chinese(), is_chinese_name() (+27 more)

### Community 2 - "LLM Post-merge Pipeline"
Cohesion: 0.07
Nodes (30): combine_musescorer_outputs(), discover_and_evaluate(), eval_csv(), eval_musescorer_dir(), main(), write_metrics_md(), best_representative(), info_score() (+22 more)

### Community 3 - "Wu Disambiguator WhoIsWho"
Cohesion: 0.07
Nodes (30): check_dependencies(), convert_result(), main(), preflight(), prepare_assets(), run_snd(), stage_train(), write_train_only_plain_text() (+22 more)

### Community 4 - "MuseScorer Improved"
Cohesion: 0.07
Nodes (32): compute_temporal_span(), create_cluster_profile(), create_enhanced_author_record_description(), embed_texts(), extract_author_name_parts(), extract_coauthors_from_key(), extract_venue_from_key(), filter_atomic_names() (+24 more)

### Community 5 - "ChatGLM Core Model"
Cohesion: 0.06
Nodes (8): apply_rotary_pos_emb(), ChatGLMForConditionalGeneration, ChatGLMForSequenceClassification, ChatGLMModel, ChatGLMPreTrainedModel, InvalidScoreLogitsProcessor, RMSNorm, split_tensor_along_last_dim()

### Community 6 - "WhoIsWho Feature Deps"
Cohesion: 0.14
Nodes (8): version2path(), merge_final_simi_pickle(), FeatDataLoader, random_select_instance(), load_pickle(), save_pickle(), set_log(), set_seed()

### Community 7 - "WhoIsWho Data Pipeline"
Cohesion: 0.11
Nodes (28): download_data(), pipeline(), RNDFilePathConfig, dump_features_relations_to_file(), dump_name_pubs(), dump_plain_texts_to_file(), get_author_index_father(), get_name2aid2pid() (+20 more)

### Community 8 - "Name Matching Tools"
Cohesion: 0.11
Nodes (32): FindMain(), MatchName(), cleaning_name(), hash_matching(), is_chinese_name(), list_excluding(), list_matching(), pinyin() (+24 more)

### Community 9 - "ChatGLM3 Generation"
Cohesion: 0.08
Nodes (5): apply_rotary_pos_emb(), ChatGLMForConditionalGeneration, InvalidScoreLogitsProcessor, RMSNorm, split_tensor_along_last_dim()

### Community 10 - "Wu Similarity Graph"
Cohesion: 0.09
Nodes (15): build_similarity_graph(), compute_similarity(), disambiguate_name(), enrich_dataframe(), build_coauthors(), generate_pub_id(), load_index(), main() (+7 more)

### Community 11 - "ChatGLM4 Generation"
Cohesion: 0.09
Nodes (5): apply_rotary_pos_emb(), ChatGLMForConditionalGeneration, InvalidScoreLogitsProcessor, RMSNorm, split_tensor_along_last_dim()

### Community 12 - "ChatGLM Config"
Cohesion: 0.08
Nodes (9): ChatGLMConfig, _config_to_kwargs(), CoreAttention, Embedding, GLMBlock, MLP, SelfAttention, Embedding (+1 more)

### Community 13 - "Poster and Comparison Charts"
Cohesion: 0.11
Nodes (14): add_pic(), add_run(), add_tb(), build_poster(), build_preview(), card(), fig_ablation(), fig_clusters() (+6 more)

### Community 14 - "AND Baseline Common"
Cohesion: 0.13
Nodes (13): build_candidate_table(), candidate_pairs_for_name(), cluster_pair_features(), cluster_purity(), jaccard(), make_cluster_ids_global(), per_name_metrics(), representative_pair_label() (+5 more)

### Community 15 - "Replica Ollama Runner"
Cohesion: 0.14
Nodes (14): create_cluster_output(), main(), build_pub_obj(), connected_components(), find(), union(), main(), build_pub_obj() (+6 more)

### Community 16 - "MuseScorer Mixed FAISS"
Cohesion: 0.11
Nodes (9): compute_temporal_span(), create_cluster_profile(), create_enhanced_author_record_description(), extract_author_name_parts(), extract_coauthors_from_key(), extract_venue_from_key(), normalize_author_name(), OllamaAgent (+1 more)

### Community 17 - "MuseScorer Baseline"
Cohesion: 0.10
Nodes (12): annotate_record(), create_author_record_description(), create_user_query(), embed_texts(), export_annotations(), extract_annotation_from_noisy_text(), load_checkpoint(), load_experiment_csv() (+4 more)

### Community 18 - "LLM on Baselines Runner"
Cohesion: 0.17
Nodes (14): load_cluster_csv(), choose_names(), cluster_count(), count_candidates(), evaluate(), main(), materialize_subsets(), parse_methods() (+6 more)

### Community 19 - "Graph Model Batching"
Cohesion: 0.13
Nodes (11): get_batch(), gnn_train(), train(), valid(), GAT, HR(), infonce(), matchingModel (+3 more)

### Community 20 - "SND Training Metapaths"
Cohesion: 0.10
Nodes (7): MetaPathGenerator, RelationalFeatures, SemanticFeatures, DBSCANModel, dump_result(), SNDTrainer, tanimoto()

### Community 21 - "Method Comparison Script"
Cohesion: 0.12
Nodes (10): compare_results(), _ensure_pub_id(), evaluate_against_author(), _format_cmd_for_print(), generate_pub_id(), main(), _pairwise_prf(), parse_json_from_stdout() (+2 more)

### Community 22 - "MuseScorer Disambiguation"
Cohesion: 0.14
Nodes (15): annotate_record(), create_author_record_description(), create_cluster_output(), create_user_query(), embed_texts(), export_annotations(), extract_annotation_from_noisy_text(), generate_pub_id() (+7 more)

### Community 23 - "Graph Pair Dataloader"
Cohesion: 0.14
Nodes (14): get_embedding(), GraphPairDataset, load_all_edge(), load_all_node(), map_path_num(), nodename2index(), prepare_graph_files(), rev_edges() (+6 more)

### Community 24 - "Phi4 Partial Analysis"
Cohesion: 0.14
Nodes (8): analyze_clustering_behavior(), parse_terminal_output(), is_contains_chinese(), match_name(), tokenize_name(), is_contains_chinese(), match_name(), dump_paper_emb()

### Community 25 - "Benchmark Runner Handoff"
Cohesion: 0.20
Nodes (16): add_files(), main(), citation_pkl_path(), main(), maybe_build_musescorer_csv(), maybe_fetch_citations(), musescorer_csv_path(), parse_methods() (+8 more)

### Community 26 - "LightGBM Pairwise Baseline"
Cohesion: 0.18
Nodes (9): choose_probability_threshold(), classifier_metrics(), fit_models(), load_embedding_cache(), main(), positive_probability(), probabilities_to_map(), run() (+1 more)

### Community 27 - "Citation Fetching"
Cohesion: 0.20
Nodes (15): build_index(), collect_paper_ids(), extract_doi_from_text(), fetch_openalex_work_by_doi(), fetch_openalex_work_by_title_year(), fetch_s2_by_doi_batch(), main(), norm_title() (+7 more)

### Community 28 - "RND Cell Classifier"
Cohesion: 0.14
Nodes (6): CellModel, fit_gbd_model(), GBDTModel, get_gbd_model(), get_gbd_pred(), RNDTrainer

### Community 29 - "Post-merge Study Design"
Cohesion: 0.15
Nodes (19): Core AND Baselines Full-run Guide, T1: Interpretable Score-threshold Judge, llama3.3 Required Model, LLM Judgment on Completed Baselines, run_llm_on_baselines.py (resumable, dry-run manifest), A1: Ablation without Dual-signal Gating, Dual-signal Candidate Gating, Post-merge Experiment Matrix (W0, W1, R1, P1, P0, A1-A3) (+11 more)

### Community 30 - "FAISS Eval Scripts"
Cohesion: 0.11
Nodes (4): pairwise_prf(), pairwise_prf(), evaluate_mixed_clustering(), pairwise_metrics()

### Community 31 - "Poster Content"
Cohesion: 0.15
Nodes (14): Stronger Bases S2 LightGBM / U2 SPECTER2 / SND (LLM not run yet), Llama 3.3, Ablations (A1 no dual-signal 0.719, A2 Mistral 0.680, A3 20-pair cap 0.679), Bellini College of AI, Cybersecurity and Computing, CRA UR2PhD Program, Florida High Tech Corridor, Llama 3.3 Judge (via Ollama), Mistral (+6 more)

### Community 32 - "ChatGLM4 Transformer"
Cohesion: 0.12
Nodes (6): _config_to_kwargs(), GLMBlock, GLMTransformer, build_layer(), MLP, SelfAttention

### Community 33 - "Threshold Merge Baseline"
Cohesion: 0.22
Nodes (9): apply_pair_decisions(), make_name_folds(), validate_name_folds(), accepted_map(), add_score(), choose_threshold(), main(), run() (+1 more)

### Community 34 - "BOND Diagram"
Cohesion: 0.15
Nodes (18): Baseline SND pipeline (decoupled), BOND (multi-task metric learning + clustering), Cluster-aware loss L_cluster, Clustering stage, DBSCAN, FC layer + inner product (cluster-assignment head), Figure 2: Overall framework of BOND and other SND methods, GAT encoder (+10 more)

### Community 36 - "SPECTER2 HAC Baseline"
Cohesion: 0.21
Nodes (7): save_json(), encode_specter2(), labels_for_threshold(), main(), name_linkages(), paper_text(), run()

### Community 37 - "IND Trainer Loop"
Cohesion: 0.12
Nodes (3): EvalInputContainer, INDTrainer, LoRATrainer

### Community 38 - "Semantic Scholar Fetcher"
Cohesion: 0.21
Nodes (8): build_index(), fetch_batch(), load_dois(), main(), normalize_doi(), parse_paper(), RateLimiter, worker()

### Community 39 - "Training Arguments"
Cohesion: 0.22
Nodes (3): DataTrainingArguments, GLMTrainingArguments, ModelArguments

### Community 40 - "ChatGLM Transformer Blocks"
Cohesion: 0.12
Nodes (5): _config_to_kwargs(), CoreAttention, GLMBlock, MLP, SelfAttention

### Community 41 - "Word2Vec SND Features"
Cohesion: 0.22
Nodes (10): dump_data(), load_json(), dump_features_relations_to_file(), read_raw_pubs(), unify_name_order(), check_mkdir(), dump_corpus(), dump_paper_emb() (+2 more)

### Community 42 - "Ad-hoc RND Features"
Cohesion: 0.16
Nodes (5): generate_feature(), AdhocFeatures, ProcessFeature, GraphFeatures, OagbertFeatures

### Community 43 - "ChatGLM4 Classifier"
Cohesion: 0.14
Nodes (3): ChatGLMForSequenceClassification, ChatGLMModel, ChatGLMPreTrainedModel

### Community 44 - "BOND Data Loading"
Cohesion: 0.27
Nodes (4): load_dataset(), load_graph(), generate_pair(), tanimoto()

### Community 45 - "WhoIsWho Baseline Docs"
Cohesion: 0.15
Nodes (15): SND-all Official-code Train-only Rerun, Chen et al. 2023 WhoIsWho Benchmark (KDD), SND: Official WhoIsWho SND-all, train-only, WhoIsWho na-v3 Train Split (160 names), BOND: Bootstrapping From-Scratch Name Disambiguation, BONDTrainer, Cheng et al. 2024 BOND (WWW), ESBTrainer (BOND+) (+7 more)

### Community 46 - "Reference Smoke Results"
Cohesion: 0.18
Nodes (15): Post-merge study smoke summary (1157 records), Reference baseline results (na-v3 train), whoiswho_after_llm_smart_v2.csv (Wu + LLM post-merge smart v2, F1 0.6977), whoiswho_wu_cit_run.csv (Wu graph + citation index, F1 0.6325), T1 tuned threshold judge (macro F1 0.6484), Extended AND study global micro table (74117 records), Ablations A1-A3 (no dual, mistral model, pair cap 20), Dual-signal candidate gating (+7 more)

### Community 49 - "REU Abstract"
Cohesion: 0.15
Nodes (14): USF REU Poster Abstract Draft: Selective LLM Judgment for Author Name Disambiguation, Bootstrap Confidence Intervals, Ishfat Abrar Islam, Ken Christensen, Supervised Pairwise Classifiers (Logistic Regression, LightGBM 0.733), WhoIsWho Pairwise Precision/Recall/F1 (Per-Name Macro), Rule-Based Merging (0.624), Official SND Pipeline (0.885) (+6 more)

### Community 51 - "MIND Architecture Diagram"
Cohesion: 0.21
Nodes (13): MIND Model Architecture Diagram, Graph Encoder (frozen), <Graph> Token, Anomaly Detection Instruction Prompt (main cluster Yes/No), [Key info] Raw Text Tokens, <label_token> Classification Token, LLM Backbone, Paper Metadata Input (Title, Authors, Orgs, Venue) (+5 more)

### Community 52 - "Llama Rotary Embeddings"
Cohesion: 0.21
Nodes (3): LlamaDynamicNTKScalingRotaryEmbedding, LlamaLinearScalingRotaryEmbedding, LlamaRotaryEmbedding

### Community 54 - "Bootstrap CI Metrics"
Cohesion: 0.23
Nodes (8): bootstrap_mean_ci(), evaluate_dataframe(), official_pairwise_metrics(), paired_bootstrap_difference(), pairwise_metrics(), main(), markdown(), parse_comparison()

### Community 56 - "ChatGLM3 Classifier"
Cohesion: 0.19
Nodes (3): ChatGLMForSequenceClassification, ChatGLMModel, ChatGLMPreTrainedModel

### Community 57 - "ChatGLM3 Prefix Encoder"
Cohesion: 0.17
Nodes (3): default_init(), PrefixEncoder, RotaryEmbedding

### Community 58 - "ChatGLM Prefix Encoder"
Cohesion: 0.17
Nodes (3): default_init(), PrefixEncoder, RotaryEmbedding

### Community 60 - "Llama Classifier"
Cohesion: 0.19
Nodes (3): LlamaForSequenceClassification, LlamaModel, LlamaPreTrainedModel

### Community 61 - "Qwen2 Rotary Attention"
Cohesion: 0.29
Nodes (3): apply_rotary_pos_emb(), repeat_kv(), rotate_half()

### Community 62 - "Qwen2 Classifier"
Cohesion: 0.19
Nodes (3): Qwen2ForSequenceClassification, Qwen2Model, Qwen2PreTrainedModel

### Community 65 - "Mixed Run Logs"
Cohesion: 0.20
Nodes (8): FAISS index (dim 384), MuseScorer mixed-mode run (mixed_200.csv, K=15, phi4), Ollama LLM agent (phi4), MuseScorer mixed-mode run (mixed_dataset.csv, 600 records, K=10, phi4), Phi4 Partial Run Analysis, Phi4 vs Mistral comparison (K=15, 200 records), Python dependencies (pandas, networkx, ollama, faiss-cpu, sentence-transformers, adapters, lightgbm), S2 LightGBM pairwise classifier (macro F1 0.7330)

### Community 66 - "Professor README Methods"
Cohesion: 0.18
Nodes (12): P0: LLM Judge on W0, W0: Wu Graph Metadata Only, MuseScorer Improved (FAISS + LLM), OpenAlex Citation Index (whoiswho_fetch_citations.py), Graph + LLM Post-merge (smart v2), Reference Results (Wu+cit 0.6325, LLM post-merge 0.6977), run_benchmark.py orchestrator, Wu Graph Baseline (run_benchmark --method wu) (+4 more)

### Community 67 - "F1 Figure"
Cohesion: 0.24
Nodes (11): Figure F1: WhoIsWho na-v3 macro F1 bar chart (LLM as plug-in judge, 95% bootstrap CI), 95% bootstrap confidence interval, P1 LLM on W1 (F1 0.716), Official per-name macro F1 metric, R1 Rule merge (F1 0.624), S2 LightGBM (F1 0.733), SND (F1 0.885), T1 Threshold (F1 0.648) (+3 more)

### Community 68 - "Precision-Recall Figure"
Cohesion: 0.20
Nodes (11): Finding: LLM lifts recall without wrecking precision on Wu, Macro Pairwise Precision/Recall, P1 (balanced, P 0.81, R 0.67), Precision vs Recall by Method on Wu (fig_pr), R1 (recall up 0.76, precision collapses 0.58), S2 (P 0.79, R 0.72), SND (P 0.85, R 0.95), T1 (P 0.84, R 0.56) (+3 more)

### Community 69 - "SND Preprocessing"
Cohesion: 0.33
Nodes (6): dump_name_pubs(), read_pubinfo(), dump_json(), save_results(), pipeline(), set_params()

### Community 70 - "Llama Rotary Apply"
Cohesion: 0.30
Nodes (3): apply_rotary_pos_emb(), repeat_kv(), rotate_half()

### Community 72 - "LLM Cost Benchmark"
Cohesion: 0.40
Nodes (8): main(), Result, run_dry(), run_hf(), run_openai(), summarize(), tokenize_estimate(), write_csv()

### Community 73 - "Clustering Evaluation"
Cohesion: 0.24
Nodes (4): compare_methods(), evaluate_clustering(), main(), pairwise_prf()

### Community 74 - "Llama Decoder Layer"
Cohesion: 0.22
Nodes (3): LlamaDecoderLayer, LlamaMLP, LlamaRMSNorm

### Community 75 - "Qwen2 Decoder Layer"
Cohesion: 0.22
Nodes (3): Qwen2DecoderLayer, Qwen2MLP, Qwen2RMSNorm

### Community 76 - "MIND Paper and Deps"
Cohesion: 0.18
Nodes (11): Grattafiori et al. 2024 Llama 3 Herd of Models, IND-WhoIsWho Dataset (KDD Cup 2024), Meta-Llama-3-8B + RoBERTa + GCCAD Embeddings, MIND: Multi-Modal Structure-Enhanced LM for Incorrect Assignment Detection, Pang et al. 2024 MIND (arXiv:2412.03930), Three-stage LoRA Training (text, graph projections), cogdl==0.6, deepspeed==0.13.1 (+3 more)

### Community 77 - "Llama 3.2 Cascade Results"
Cohesion: 0.22
Nodes (10): Accept-all rule control, Medium-scale LLM cascade study (20 names, Llama 3.2), Medium Llama 3.2 cascade macro per-name table (8836 records), Medium Llama 3.2 cascade global micro table (8836 records), Results layout, SPECTER2 embedding cache (gitignored), Extended AND study official macro per-name table (74117 records), S1 supervised pairwise classifier (macro F1 0.7242) (+2 more)

### Community 78 - "DBLP v18 Index Stream"
Cohesion: 0.27
Nodes (5): build_index(), count_jsonl_lines(), load_dblp_keys(), main(), normalize_doi()

### Community 79 - "Llama Attention"
Cohesion: 0.20
Nodes (3): LlamaAttention, LlamaFlashAttention2, LlamaSdpaAttention

### Community 81 - "Qwen2 Attention"
Cohesion: 0.22
Nodes (3): Qwen2Attention, Qwen2FlashAttention2, Qwen2SdpaAttention

### Community 82 - "DBLP Subset Creation"
Cohesion: 0.38
Nodes (6): compute_atomic_name(), count_atomic_names(), create_subset_csv(), extract_publication_fields(), iter_elements(), write_subset()

### Community 83 - "Final Performance Analysis"
Cohesion: 0.24
Nodes (9): Cross-atomic-name Over-merging, Mistral Model (stable, 11x faster), Final Performance Analysis: MuseScorer, phi4 Model (crashed, 0.09 rec/sec), Y Zhang Single-name Run (F1 0.7021, phi4), Mixed vs Single Atomic Name Comparison, Mixed Dataset 600 Records (F1 0.0452), Over-merging: 306 Authors into 70 Clusters (+1 more)

### Community 84 - "Macro F1 Chart"
Cohesion: 0.22
Nodes (10): Macro F1 Results Chart (WhoIsWho na-v3), Official Macro F1 metric, P1 LLM Judge (0.716), R1 Rule Merge (0.624), S2 LightGBM (0.733), SND (0.885, best), T1 Threshold (0.648), U2 SPECTER2 (0.757) (+2 more)

### Community 85 - "Post-merge Study Runner"
Cohesion: 0.38
Nodes (6): eval_csv(), main(), parse_merge_stats(), run_merge(), run_wu(), write_summary()

### Community 87 - "GLM Trainer Metrics"
Cohesion: 0.27
Nodes (3): cal_auc_map(), compute_metrics(), GLMTrainer

### Community 88 - "Ablation Figure"
Cohesion: 0.25
Nodes (6): A1: no dual-signal gating, looser pairs (Macro F1 0.719), A2: Mistral instead of Llama (Macro F1 0.680), A3: max 20 pairs instead of 50 (Macro F1 0.679), Ablation Chart: Model Choice and Pair Budget Matter More Than Gating, Macro F1 (metric), P1: Llama 3.3, dual-signal, 50 pairs (Macro F1 0.716)

### Community 89 - "F1 Preview Figure"
Cohesion: 0.31
Nodes (9): Fig F1: Official per-name macro F1 by method, P1 LLM judge on W1 (F1 0.716), Official per-name macro F1 (metric), R1 Rule merge (F1 0.624), S2 LightGBM base (F1 0.733), SND base (F1 0.885), T1 Threshold (F1 0.648), U2 SPECTER2 base (F1 0.757) (+1 more)

### Community 90 - "One-Slide Preview"
Cohesion: 0.25
Nodes (9): Official Per-Name Macro F1 Bar Chart (W1/R1/T1/P1/S2/U2/SND), P1 LLM on W1 (0.716 F1), R1 Rule Merge (0.624 F1), One-Slide Research Preview: Selective LLM Judgment for AND, T1 Threshold Judge (0.648 F1), W1 Wu Graph (0.596 F1), Citation-Augmented Wu Graph Baseline, OpenAlex / Semantic Scholar Citations (+1 more)

### Community 91 - "Replica Test Wrapper"
Cohesion: 0.31
Nodes (4): check_file_exists(), cleanup_files(), main(), run_command()

### Community 94 - "ChatGLM4 Attention"
Cohesion: 0.28
Nodes (3): CoreAttention, FlashAttention2, SdpaAttention

### Community 97 - "Graph Dump"
Cohesion: 0.43
Nodes (6): build_graph(), gen_relations(), save_emb(), save_graph(), save_label_pubs(), load_data()

### Community 99 - "WhoIsWho Pipeline Diagram"
Cohesion: 0.32
Nodes (8): Your Machine Learning Model, Feature Creation, Model Construction, WhoIsWho Toolkit Pipeline (Figure 9), WhoIsWho Benchmark, WhoIsWho Data Loader, WhoIsWho Evaluator, WhoIsWho Leaderboard

### Community 100 - "WhoIsWho Data Download"
Cohesion: 0.48
Nodes (4): cdn_url(), download_file(), download_version(), main()

### Community 101 - "Pipeline Figure"
Cohesion: 0.38
Nodes (4): Llama 3.3 Judge (pairwise same-person YES/NO), Selective LLM Post-Merge Pipeline (figure), Stronger Bases: S2 LightGBM, U2 SPECTER2, SND (not yet LLM-judged), Wu Graph (W1): co-author, citation, co-citation, keyword, institution edges

### Community 104 - "REU Symposium Form"
Cohesion: 0.40
Nodes (5): Pairwise precision/recall/F1 within atomic name, USF REU Symposium form answers, Author name disambiguation (AND), Per-name macro F1 with bootstrap confidence intervals, Selective LLM Judgment for Author Name Disambiguation (poster abstract)

### Community 105 - "WhoIsWho Toolkit Modules"
Cohesion: 0.33
Nodes (6): Four-module Pipeline (Data Loader, Feature Creation, Model Construction, Evaluator), RND: Real-time Name Disambiguation, RNDTrainer, SNDTrainer, gensim==3.8.3, lightgbm==2.3.0

### Community 106 - "Cluster Count Figure"
Cohesion: 0.50
Nodes (5): Figure: Predicted Clusters per Base Method, Predicted Cluster Count Metric, Shared Judge Applied Over Base Clusterings, SND Base (2,777 clusters, fewest), Stronger Bases Already Merge More (Better Starting Point for Same Judge)

### Community 107 - "Problem Figure"
Cohesion: 0.50
Nodes (4): Figure: Same Name, Different People (Wei Zhang example), Same Name, Different People (Name Ambiguity), Cluster Merge Result (A+B merged, C kept separate), W1 Initial Clusters (A, B split person 1; C person 2)

### Community 111 - "Supervised Pair Judges"
Cohesion: 0.67
Nodes (3): S1: Logistic-regression Pair Judge, S2: LightGBM Pair Judge, S2: LightGBM Pairwise

### Community 117 - "Bootstrap CI Evaluation"
Cohesion: 0.67
Nodes (3): evaluate_extended_study.py combined evaluation, Paired Bootstrap Confidence Intervals, Official Per-name Macro F1 (vs global micro)

### Community 118 - "SPECTER2 Baseline Docs"
Cohesion: 1.00
Nodes (3): U2: SPECTER2 Embeddings + Agglomerative Clustering, Singh et al. 2023 SciRepEval / SPECTER2, U2: SPECTER2 + HAC

## Knowledge Gaps
- **85 isolated node(s):** `Graphify Knowledge Graph Usage Rules`, `S2: LightGBM Pairwise`, `Llama 3.2 All-NO Capacity Failure (0/2,734 pairs)`, `REU Symposium Poster`, `Schulz et al. 2014 (EPJ Data Sci.)` (+80 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 701 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **41 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `ChatGLMConfig` connect `ChatGLM Config` to `MIND Model Imports`, `ChatGLM4 Transformer`, `ChatGLM Core Model`, `ChatGLM Transformer Blocks`, `ChatGLM3 Generation`, `ChatGLM4 Generation`, `ChatGLM4 Classifier`, `ChatGLM3 Transformer`, `ChatGLM Transformer`, `ChatGLM3 Classifier`, `ChatGLM3 Prefix Encoder`, `ChatGLM Prefix Encoder`, `ChatGLM4 Rotary`, `ChatGLM4 Attention`?**
  _High betweenness centrality (0.040) - this node is a cross-community bridge._
- **Are the 32 inferred relationships involving `ChatGLMConfig` (e.g. with `ChatGLMForConditionalGeneration` and `ChatGLMForSequenceClassification`) actually correct?**
  _`ChatGLMConfig` has 32 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Graphify Knowledge Graph Usage Rules`, `S2: LightGBM Pairwise`, `Llama 3.2 All-NO Capacity Failure (0/2,734 pairs)` to the rest of the system?**
  _85 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `MIND Model Imports` be split into smaller, more focused modules?**
  _Cohesion score 0.05970149253731343 - nodes in this community are weakly interconnected._
- **Why does `ChatGLMForConditionalGeneration` connect `ChatGLM Core Model` to `MIND Model Imports`, `ChatGLM Config`?**
  _High betweenness centrality (0.021) - this node is a cross-community bridge._
- **Should `Pairwise PRF Eval Utils` be split into smaller, more focused modules?**
  _Cohesion score 0.0750151240169389 - nodes in this community are weakly interconnected._
- **Why does `featureGeneration` connect `Feature Generation` to `Ad-hoc RND Features`, `WhoIsWho Feature Deps`?**
  _High betweenness centrality (0.019) - this node is a cross-community bridge._