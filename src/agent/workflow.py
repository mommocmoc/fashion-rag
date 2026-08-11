import os
import json
from typing import Dict, Any, List, Optional, TypedDict
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from src.embeddings.gemini import GeminiEmbedder
from src.vectorstore.qdrant import QdrantFashionStore

load_dotenv()

class ParsedFashionIntent(BaseModel):
    search_keywords: str = Field(description="English search keywords generated for vector search")
    masterCategory: Optional[str] = Field(None, description="Apparel, Footwear, Accessories, Personal Care, etc.")
    subCategory: Optional[str] = Field(None, description="Topwear, Bottomwear, Shoes, Bags, Watches, Eyewear, Belts, etc.")
    articleType: Optional[str] = Field(None, description="Tshirts, Jeans, Formal Shoes, Handbags, Shirts, Dresses, etc.")
    baseColour: Optional[str] = Field(None, description="Black, Blue, White, Red, Navy Blue, Beige, Grey, Brown, Silver, Gold, etc.")
    gender: Optional[str] = Field(None, description="Men, Women, Unisex, Boys, Girls")
    season: Optional[str] = Field(None, description="Fall, Summer, Winter, Spring, All Season")

class AgentState(TypedDict):
    query: str
    search_query: str
    image_path: Optional[str]
    query_type: str  # 'text', 'image', 'filtered', 'multimodal'
    filters: Dict[str, Any]
    retrieved_items: List[Dict[str, Any]]
    retry_count: int
    max_retries: int
    evaluation_passed: bool
    evaluation_reason: str
    final_response: str
    reasoning_logs: List[Dict[str, Any]]

class FashionRAGAgent:
    """
    LangGraph Fashion RAG Agent with Dynamic LLM Intent Parsing & Structured Pydantic Output Schema.
    Router (LLM Vision Intent Parser) -> Search (Vector + Dynamic Filter) -> Reranker -> Evaluator -> Generator
    """
    def __init__(self, embedder=None, vector_store=None):
        self.embedder = embedder or GeminiEmbedder()
        self.vector_store = vector_store or QdrantFashionStore()
        self.graph = self._build_graph()

    def _add_log(self, state: AgentState, step: str, details: str):
        state["reasoning_logs"].append({
            "step": step,
            "details": details,
            "retry_count": state.get("retry_count", 0)
        })

    # --- NODES ---
    
    def router_node(self, state: AgentState) -> AgentState:
        """Node 1: Dynamic LLM Vision Intent Parsing & Structured Pydantic Output Schema Extraction"""
        query = state["query"]
        image_path = state.get("image_path")
        
        state["reasoning_logs"] = state.get("reasoning_logs", [])
        filters = {}
        search_query = query if query else "fashion product"
        query_type = "text"

        if image_path and os.path.exists(image_path):
            if query and query.strip():
                query_type = "multimodal"
            else:
                query_type = "image"
        elif query and query.strip():
            query_type = "text"

        state["query_type"] = query_type

        # Structured Output Parsing via Gemini 3.5 Flash-Lite Vision
        if self.embedder.client:
            try:
                from google.genai import types
                from PIL import Image

                contents = []
                if image_path and os.path.exists(image_path):
                    try:
                        img = Image.open(image_path)
                        contents.append(img)
                    except Exception:
                        pass
                
                prompt_instruction = f"""You are an expert e-commerce fashion search intent parser and vision analyst.
Analyze the user's input (natural language text query and/or fashion product image) and map it into structured metadata matching dataset headers:
- "search_keywords": English keywords describing the item/style for vector search.
- "masterCategory": "Apparel", "Footwear", "Accessories", or "Personal Care" (or null if ambiguous)
- "subCategory": "Topwear", "Bottomwear", "Shoes", "Bags", "Watches", "Eyewear", "Belts", "Socks", "Dress", etc.
- "articleType": Specific item type (e.g. "Tshirts", "Jeans", "Formal Shoes", "Handbags", "Shirts", "Dresses")
- "baseColour": Color name in English (e.g. "Black", "Blue", "White", "Red", "Navy Blue", "Beige", "Grey", "Brown", "Silver", "Gold")
- "gender": "Men", "Women", "Unisex", "Boys", or "Girls"
- "season": "Fall", "Summer", "Winter", "Spring", or "All Season"

User Text Input: "{query if query else 'Analyze the attached image and recommend matching fashion items'}"

Return ONLY valid JSON complying with the schema."""

                contents.append(prompt_instruction)

                res = self.embedder.client.models.generate_content(
                    model="models/gemini-3.5-flash-lite",
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ParsedFashionIntent
                    )
                )

                if res.text:
                    intent_json = json.loads(res.text)
                    search_keywords = intent_json.get("search_keywords", search_query)
                    search_query = f"{query} ({search_keywords})" if query else search_keywords

                    # Map structured output fields into Qdrant Payload Filter
                    if intent_json.get("masterCategory"):
                        filters["category"] = intent_json["masterCategory"]
                    if intent_json.get("subCategory"):
                        filters["subcategory"] = intent_json["subCategory"]
                    if intent_json.get("gender"):
                        filters["gender"] = intent_json["gender"]

                    self._add_log(
                        state, 
                        f"Router Node ({query_type.upper()} Vision Intent Parser)", 
                        f"🧠 Structured Output Schema: {json.dumps(intent_json, ensure_ascii=False)}"
                    )

            except Exception as e:
                self._add_log(state, "Router Node", f"⚠️ Intent parsing fallback: {e}")

        state["search_query"] = search_query
        state["filters"] = filters
        return state

    def search_node(self, state: AgentState) -> AgentState:
        """Node 2: Retrieval via Qdrant Vector Store (Vector + Dynamic Filter)"""
        search_query = state.get("search_query", state["query"])
        query_type = state["query_type"]
        image_path = state.get("image_path")
        filters = state.get("filters", {})
        
        if query_type == "multimodal" and image_path and os.path.exists(image_path):
            vec = self.embedder.embed_image_text(search_query, image_path)
            results = self.vector_store.search_by_image_text(vec, top_k=10, filters=filters)
            self._add_log(state, "Search Node", f"🎨 Executing Joint Multimodal (Image+Text) Vector Search.")
        elif query_type == "image" and image_path and os.path.exists(image_path):
            vec = self.embedder.embed_image(image_path)
            results = self.vector_store.search_by_image(vec, top_k=10, filters=filters)
            self._add_log(state, "Search Node", f"🖼 Executing Image Vector Search.")
        else:
            vec = self.embedder.embed_text(search_query)
            results = self.vector_store.search_by_text(vec, top_k=10, filters=filters)
            self._add_log(state, "Search Node", f"📝 Executing Text Vector Search.")
            
        # Fallback to un-filtered search if strict filters returned 0 items
        if not results and filters:
            self._add_log(state, "Search Node", f"⚠️ Filtered search returned 0 items. Falling back to un-filtered vector search.")
            vec = self.embedder.embed_text(search_query)
            results = self.vector_store.search_by_text(vec, top_k=10, filters=None)
            
        # Filter out invalid NaN product names
        valid_results = [r for r in results if r.get("name") and str(r.get("name")).lower() != "nan"]
        
        state["retrieved_items"] = valid_results[:10]
        self._add_log(state, "Search Node", f"✅ Retrieved {len(state['retrieved_items'])} valid candidate items from Qdrant.")
        return state

    def reranker_node(self, state: AgentState) -> AgentState:
        """Node 3: Dynamic LLM Reranking via Gemini Flash-Lite"""
        items = state.get("retrieved_items", [])
        query = state["query"]

        if not items:
            self._add_log(state, "Reranker Node", "⚠️ No retrieved items to rerank.")
            return state

        if self.embedder.client:
            try:
                from google.genai import types

                candidates_summary = [
                    {
                        "candidate_index": idx,
                        "id": item.get("id"),
                        "name": item.get("name"),
                        "category": item.get("category"),
                        "subcategory": item.get("subcategory"),
                        "color": item.get("color"),
                        "gender": item.get("gender"),
                        "season": item.get("season"),
                        "description": item.get("description"),
                        "initial_vector_score": round(item.get("score", 0.0), 3),
                    }
                    for idx, item in enumerate(items)
                ]

                prompt = f"""You are an expert AI fashion stylist and product reranker.
Your task is to re-rank the following candidate fashion products based on how well they match the user's request, considering style, seasonality, gender, TPO (Time, Place, Occasion), and overall aesthetic harmony.

User Query: "{query}"

Candidates:
{json.dumps(candidates_summary, ensure_ascii=False, indent=2)}

Instructions:
1. Carefully analyze each candidate against the User Query.
2. Assign a relevance score between 0.0 and 1.0 (where 1.0 is a perfect style match).
3. Provide a concise 1-sentence explanation ("reason") in Korean explaining why this item fits (or doesn't fit) the query.
4. Return ONLY a valid JSON object with the following schema:
{{
  "reranked_results": [
    {{
      "candidate_index": 0,
      "relevance_score": 0.95,
      "reason": "..."
    }}
  ]
}}"""

                res = self.embedder.client.models.generate_content(
                    model="models/gemini-3.5-flash-lite",
                    contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json")
                )

                if res.text:
                    rerank_data = json.loads(res.text)
                    ranked_list = rerank_data.get("reranked_results", [])

                    idx_map = {r.get("candidate_index"): r for r in ranked_list if "candidate_index" in r}
                    
                    reranked_items = []
                    for idx, item in enumerate(items):
                        rank_info = idx_map.get(idx, {})
                        new_item = dict(item)
                        new_item["rerank_score"] = float(rank_info.get("relevance_score", item.get("score", 0.0)))
                        new_item["rerank_reason"] = rank_info.get("reason", item.get("description", ""))
                        reranked_items.append(new_item)

                    reranked_items.sort(key=lambda x: x.get("rerank_score", 0.0), reverse=True)
                    state["retrieved_items"] = reranked_items

                    self._add_log(
                        state, 
                        "Reranker Node (LLM Reranker)", 
                        f"✨ LLM Reranked {len(reranked_items)} items. Top item: '{reranked_items[0].get('name')}' (Score: {reranked_items[0].get('rerank_score', 0.0):.2f})"
                    )

            except Exception as e:
                self._add_log(state, "Reranker Node", f"⚠️ LLM Reranker fallback: {e}")

        return state

    def evaluator_node(self, state: AgentState) -> AgentState:
        """Node 4: Quality Evaluator & Self-Correction decision"""
        items = state.get("retrieved_items", [])
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", 2)
        
        if not items:
            passed = False
            reason = "No items retrieved."
        else:
            top_score = items[0].get("rerank_score", items[0].get("score", 0.0))
            if len(items) >= 2 or top_score > 0.10:
                passed = True
                reason = f"Quality passed with top score: {top_score:.3f}"
            else:
                passed = False
                reason = f"Low relevance score ({top_score:.3f})."
                
        state["evaluation_passed"] = passed
        state["evaluation_reason"] = reason
        
        if passed:
            self._add_log(state, "Evaluator Node", f"💚 Quality Check PASSED: {reason}")
        else:
            if retry_count < max_retries:
                state["retry_count"] = retry_count + 1
                state["filters"] = {} # Relax filters on retry
                self._add_log(state, "Evaluator Node", f"🔄 Initiating Retry #{state['retry_count']}: Relaxing strict filters.")
            else:
                self._add_log(state, "Evaluator Node", f"⚠️ Max retries ({max_retries}) reached. Proceeding to generation.")
                state["evaluation_passed"] = True
                
        return state

    def generator_node(self, state: AgentState) -> AgentState:
        """Node 5: Synthesize Final Recommendation Response"""
        items = state.get("retrieved_items", [])
        original_query = state["query"]
        
        if not items:
            state["final_response"] = f"죄송합니다. '{original_query}'에 어울리는 추천 상품을 찾지 못했습니다."
            self._add_log(state, "Generator Node", "Generated fallback response.")
            return state
            
        top_items = items[:4]
        lines = [f"✨ **'{original_query}' 추천 스타일링 결과입니다!**\n"]
        for idx, item in enumerate(top_items, 1):
            name = item.get("name", "Fashion Item")
            cat = item.get("category", "")
            subcat = item.get("subcategory", "")
            color = item.get("color", "")
            gender = item.get("gender", "")
            desc = item.get("rerank_reason") or item.get("description", "")
            score = item.get("rerank_score", item.get("score", 0.0))
            
            lines.append(f"{idx}. **{name}** ({color} | {gender} {subcat})")
            lines.append(f"   - 💡 추천 분석: {desc}")
            lines.append(f"   - 🎯 스타일 적합도: `{score:.2f}`\n")
            
        state["retrieved_items"] = top_items
        state["final_response"] = "\n".join(lines)
        self._add_log(state, "Generator Node", f"Response generated with Top-{len(top_items)} product cards.")
        return state

    def _should_continue(self, state: AgentState) -> str:
        if state.get("evaluation_passed", True):
            return "generator"
        else:
            return "search"

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("router", self.router_node)
        workflow.add_node("search", self.search_node)
        workflow.add_node("reranker", self.reranker_node)
        workflow.add_node("evaluator", self.evaluator_node)
        workflow.add_node("generator", self.generator_node)
        
        workflow.set_entry_point("router")
        workflow.add_edge("router", "search")
        workflow.add_edge("search", "reranker")
        workflow.add_edge("reranker", "evaluator")
        
        workflow.add_conditional_edges(
            "evaluator",
            self._should_continue,
            {
                "generator": "generator",
                "search": "search"
            }
        )
        workflow.add_edge("generator", END)
        return workflow.compile()

    def run(self, query: str, image_path: Optional[str] = None) -> Dict[str, Any]:
        initial_state: AgentState = {
            "query": query,
            "search_query": query,
            "image_path": image_path,
            "query_type": "text",
            "filters": {},
            "retrieved_items": [],
            "retry_count": 0,
            "max_retries": 2,
            "evaluation_passed": False,
            "evaluation_reason": "",
            "final_response": "",
            "reasoning_logs": []
        }
        final_state = self.graph.invoke(initial_state)
        return {
            "query": final_state["query"],
            "query_type": final_state["query_type"],
            "response": final_state["final_response"],
            "items": final_state["retrieved_items"][:4],
            "logs": final_state["reasoning_logs"]
        }
