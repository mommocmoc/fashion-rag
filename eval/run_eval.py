import json
import time
import math
from pathlib import Path
from src.agent.workflow import FashionRAGAgent

def calculate_ndcg(rel_scores, k=5):
    """Calculate Normalized Discounted Cumulative Gain (NDCG) at K."""
    dcg = 0.0
    for i, rel in enumerate(rel_scores[:k], 1):
        if rel > 0:
            dcg += rel / math.log2(i + 1)
            
    ideal_rels = sorted(rel_scores[:k], reverse=True)
    idcg = 0.0
    for i, rel in enumerate(ideal_rels[:k], 1):
        if rel > 0:
            idcg += rel / math.log2(i + 1)
            
    return (dcg / idcg) if idcg > 0 else 0.0

def run_evaluation(queries_file: str = "eval/queries.jsonl", top_k: int = 5, agent: FashionRAGAgent = None):
    print("🧪 Starting FashionRAG Node-wise Granular Evaluation Pipeline...\n")
    if agent is None:
        agent = FashionRAGAgent()

    file_path = Path(queries_file)
    if not file_path.exists():
        print(f"❌ Evaluation query file not found at {queries_file}")
        return
        
    queries = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))
                
    total_queries = len(queries)
    
    # -------------------------------------------------------------
    # Node-wise Independent Granular Evaluation Collectors
    # -------------------------------------------------------------
    # Node 1: Router / Intent Parsing Node Stats
    node1_stats = {
        "cat_extracted_correct": 0,
        "subcat_extracted_correct": 0,
        "gender_extracted_correct": 0,
        "color_extracted_correct": 0
    }
    
    # Node 2: Retrieval & Dynamic Filter Node Stats
    node2_stats = {
        "hit_at_10": 0,       # Ground truth item/category present in top-10 candidate pool
        "fallback_triggered": 0
    }
    
    # Node 3: LLM Reranker & Reasoning Node Stats
    node3_stats = {
        "rerank_p1_matches": 0,
        "total_mrr": 0.0,
        "total_ndcg": 0.0,
        "rerank_scores_sum": 0.0
    }
    
    # Query Type Group Stats
    group_stats = {
        "text_kr": {"total": 0, "cat_pass": 0, "subcat_pass": 0, "color_pass": 0, "latencies": []},
        "text_en": {"total": 0, "cat_pass": 0, "subcat_pass": 0, "color_pass": 0, "latencies": []},
        "image": {"total": 0, "cat_pass": 0, "subcat_pass": 0, "color_pass": 0, "latencies": []},
        "multimodal": {"total": 0, "cat_pass": 0, "subcat_pass": 0, "color_pass": 0, "latencies": []}
    }
    
    all_latencies = []
    results_detail = []
    
    print(f"📊 Executing Granular Node-wise Evaluation across {total_queries} benchmark queries...")
    
    for idx, q_data in enumerate(queries, 1):
        query = q_data.get("query", "")
        q_type = q_data.get("query_type", "text")
        lang = q_data.get("lang", "kr")
        exp_cat = q_data.get("expected_category")
        exp_subcat = q_data.get("expected_subcategory")
        exp_color = q_data.get("expected_color")
        image_path = q_data.get("image_path")
        
        start_t = time.time()
        res = agent.run(query=query, image_path=image_path)
        latency_ms = (time.time() - start_t) * 1000
        all_latencies.append(latency_ms)
        
        items = res.get("items", [])
        logs = res.get("logs", [])
        
        # Extract Router Node Output from Reasoning Logs (Node 1 Output)
        router_log = next((l for l in logs if "Router Node" in l.get("step", "")), {})
        router_details = router_log.get("details", "")
        
        parsed_intent = {}
        if "Structured Output Schema:" in router_details:
            try:
                json_str = router_details.split("Structured Output Schema:")[1].strip()
                parsed_intent = json.loads(json_str)
            except Exception:
                pass
                
        # -------------------------------------------------------------
        # NODE 1 EVALUATION: Intent Parsing Accuracy
        # -------------------------------------------------------------
        ext_cat = parsed_intent.get("masterCategory")
        ext_subcat = parsed_intent.get("subCategory")
        ext_color = parsed_intent.get("baseColour")
        ext_gender = parsed_intent.get("gender")
        
        n1_cat_ok = bool(exp_cat and ext_cat and (exp_cat.lower() in ext_cat.lower() or ext_cat.lower() in exp_cat.lower()))
        n1_subcat_ok = bool(exp_subcat and ext_subcat and (exp_subcat.lower() in ext_subcat.lower() or ext_subcat.lower() in exp_subcat.lower()))
        n1_color_ok = bool(exp_color and ext_color and (exp_color.lower() in ext_color.lower() or ext_color.lower() in exp_color.lower()))
        
        if n1_cat_ok: node1_stats["cat_extracted_correct"] += 1
        if n1_subcat_ok: node1_stats["subcat_extracted_correct"] += 1
        if n1_color_ok: node1_stats["color_extracted_correct"] += 1
        
        # -------------------------------------------------------------
        # NODE 2 EVALUATION: Candidate Retrieval Recall & Hit-Rate@10
        # -------------------------------------------------------------
        has_fallback = any("Falling back to un-filtered vector search" in l.get("details", "") for l in logs)
        if has_fallback:
            node2_stats["fallback_triggered"] += 1
            
        # Hit@10: Target category is present in top-10 retrieved candidate pool
        retrieved_cats = [it.get("category", "") for it in items[:10]]
        hit_at_10 = any(exp_cat and c and (exp_cat.lower() in c.lower() or c.lower() in exp_cat.lower()) for c in retrieved_cats)
        if hit_at_10:
            node2_stats["hit_at_10"] += 1
            
        # -------------------------------------------------------------
        # NODE 3 EVALUATION: Reranking & Stylist Reasoning Precision
        # -------------------------------------------------------------
        top_item = items[0] if items else {}
        top_cat = top_item.get("category", "")
        top_subcat = top_item.get("subcategory", "")
        top_color = top_item.get("color", "")
        top_rerank_score = float(top_item.get("rerank_score", top_item.get("score", 0.0)))
        node3_stats["rerank_scores_sum"] += top_rerank_score
        
        cat_match = bool(exp_cat and top_cat and (exp_cat.lower() in top_cat.lower() or top_cat.lower() in exp_cat.lower()))
        subcat_match = bool(exp_subcat and top_subcat and (exp_subcat.lower() in top_subcat.lower() or top_subcat.lower() in exp_subcat.lower()))
        color_match = bool(exp_color and top_color and (exp_color.lower() in top_color.lower() or top_color.lower() in exp_color.lower()))
        
        if cat_match:
            node3_stats["rerank_p1_matches"] += 1

        rel_scores = []
        reciprocal_rank = 0.0
        for rank, item in enumerate(items[:top_k], 1):
            cat = item.get("category", "")
            is_m = exp_cat and cat and (exp_cat.lower() in cat.lower() or cat.lower() in exp_cat.lower())
            rel = 1.0 if is_m else 0.0
            rel_scores.append(rel)
            if is_m and reciprocal_rank == 0.0:
                reciprocal_rank = 1.0 / rank

        ndcg_val = calculate_ndcg(rel_scores, k=top_k)
        node3_stats["total_mrr"] += reciprocal_rank
        node3_stats["total_ndcg"] += ndcg_val
        
        # Group stats
        grp_key = f"text_{lang}" if q_type == "text" else q_type
        grp = group_stats.get(grp_key, group_stats["image"])
        grp["total"] += 1
        if cat_match: grp["cat_pass"] += 1
        if subcat_match: grp["subcat_pass"] += 1
        if color_match: grp["color_pass"] += 1
        grp["latencies"].append(latency_ms)
        
        q_label = query if query else "[Image Only]"
        status = "✅ PASS" if cat_match else "⚠️ MISMATCH"
        print(f"[{idx:02d}/{total_queries}] [{grp_key.upper()}] '{q_label[:22]}...' | N1 Intent Cat: {ext_cat} | N2 Hit@10: {hit_at_10} | N3 Top Match: {top_cat} ({status})")
        
        results_detail.append({
            "id": idx,
            "query": query,
            "query_type": grp_key,
            "latency_ms": round(latency_ms, 2),
            "node1_extracted_intent": parsed_intent,
            "node1_category_correct": n1_cat_ok,
            "node2_hit_at_10": hit_at_10,
            "node2_fallback_triggered": has_fallback,
            "node3_top_category": top_cat,
            "node3_cat_match": cat_match,
            "node3_subcat_match": subcat_match,
            "node3_color_match": color_match,
            "reciprocal_rank": round(reciprocal_rank, 3),
            "ndcg_at_5": round(ndcg_val, 3),
            "top_rerank_score": round(top_rerank_score, 3)
        })
        
    avg_latency = sum(all_latencies) / total_queries if total_queries else 0
    sorted_latencies = sorted(all_latencies)
    p50_latency = sorted_latencies[int(total_queries * 0.5)] if total_queries else 0
    p95_latency = sorted_latencies[int(total_queries * 0.95)] if total_queries else 0
    
    # -------------------------------------------------------------
    # Granular Node-wise Summary Computation
    # -------------------------------------------------------------
    node1_metrics = {
        "node1_category_extraction_accuracy": f"{(node1_stats['cat_extracted_correct'] / total_queries * 100):.1f}%",
        "node1_subcategory_extraction_accuracy": f"{(node1_stats['subcat_extracted_correct'] / total_queries * 100):.1f}%",
        "node1_color_extraction_accuracy": f"{(node1_stats['color_extracted_correct'] / total_queries * 100):.1f}%"
    }
    
    node2_metrics = {
        "node2_retrieval_hit_rate_at_10": f"{(node2_stats['hit_at_10'] / total_queries * 100):.1f}%",
        "node2_unfiltered_fallback_count": node2_stats["fallback_triggered"]
    }
    
    node3_metrics = {
        "node3_reranked_precision_at_1": f"{(node3_stats['rerank_p1_matches'] / total_queries * 100):.1f}%",
        "node3_mean_reciprocal_rank_mrr": round(node3_stats["total_mrr"] / total_queries, 3),
        "node3_mean_ndcg_at_5": round(node3_stats["total_ndcg"] / total_queries, 3),
        "node3_avg_rerank_score": round(node3_stats["rerank_scores_sum"] / total_queries, 3)
    }
    
    group_summary = {}
    for g_key, g_val in group_stats.items():
        tot = g_val["total"]
        g_lats = sorted(g_val["latencies"]) if g_val["latencies"] else [0]
        group_summary[g_key] = {
            "count": tot,
            "category_precision": f"{(g_val['cat_pass'] / tot * 100):.1f}%" if tot else "0.0%",
            "subcategory_precision": f"{(g_val['subcat_pass'] / tot * 100):.1f}%" if tot else "0.0%",
            "color_precision": f"{(g_val['color_pass'] / tot * 100):.1f}%" if tot else "0.0%",
            "avg_latency_ms": f"{(sum(g_lats) / tot):.1f}ms" if tot else "0ms",
            "p50_latency_ms": f"{g_lats[int(tot * 0.5)]:.1f}ms" if tot else "0ms",
            "p95_latency_ms": f"{g_lats[int(tot * 0.95)]:.1f}ms" if tot else "0ms"
        }
        
    summary = {
        "total_queries": total_queries,
        "node1_router_intent_parsing": node1_metrics,
        "node2_retrieval_and_filtering": node2_metrics,
        "node3_llm_reranker_reasoning": node3_metrics,
        "latency_avg_ms": f"{avg_latency:.1f}ms",
        "latency_p50_ms": f"{p50_latency:.1f}ms",
        "latency_p95_ms": f"{p95_latency:.1f}ms",
        "group_metrics": group_summary,
        "results": results_detail
    }
    
    print("\n=========================================================")
    print("📈 GRANULAR NODE-WISE EVALUATION SUMMARY REPORT")
    print("=========================================================")
    print("🧠 [NODE 1: Router / Intent Parsing Node Metrics]")
    print(f"  • Category Extraction Accuracy : {node1_metrics['node1_category_extraction_accuracy']}")
    print(f"  • Subcat Extraction Accuracy   : {node1_metrics['node1_subcategory_extraction_accuracy']}")
    print(f"  • Color Extraction Accuracy    : {node1_metrics['node1_color_extraction_accuracy']}")
    print("---------------------------------------------------------")
    print("📦 [NODE 2: Retrieval & Dynamic Filter Node Metrics]")
    print(f"  • Candidate Pool Hit-Rate@10   : {node2_metrics['node2_retrieval_hit_rate_at_10']}")
    print(f"  • Unfiltered Fallback Triggers : {node2_metrics['node2_unfiltered_fallback_count']}")
    print("---------------------------------------------------------")
    print("⭐ [NODE 3: LLM Reranker & Stylist Reasoning Node Metrics]")
    print(f"  • Reranked Precision@1         : {node3_metrics['node3_reranked_precision_at_1']}")
    print(f"  • Mean Reciprocal Rank (MRR@5) : {node3_metrics['node3_mean_reciprocal_rank_mrr']}")
    print(f"  • Mean NDCG@5                  : {node3_metrics['node3_mean_ndcg_at_5']}")
    print(f"  • Avg LLM Rerank Score         : {node3_metrics['node3_avg_rerank_score']}")
    print("---------------------------------------------------------")
    print(f"⚡ Overall Latency P50 / P95    : {p50_latency:.1f} ms / {p95_latency:.1f} ms")
    print("=========================================================\n")
    
    out_file = Path("eval/results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        
    print(f"💾 Node-wise evaluation summary exported to {out_file}")
    return summary

if __name__ == "__main__":
    run_evaluation()
