import json
import os
import random
from pathlib import Path
import pandas as pd

# Color & Gender Translation Mappings
COLOR_MAP = {
    "Black": "블랙", "Blue": "블루/데님", "White": "화이트", "Red": "레드",
    "Navy Blue": "네이비", "Navy": "네이비", "Beige": "베이지", "Grey": "그레이",
    "Brown": "브라운", "Pink": "핑크", "Green": "그린", "Yellow": "옐로우",
    "Silver": "실버", "Gold": "골드", "Purple": "퍼플", "Multi": "컬러풀한"
}

GENDER_MAP = {
    "Men": "남성용", "Women": "여성용", "Unisex": "남녀공용", "Boys": "남아용", "Girls": "여아용"
}

ARTICLE_MAP_KR = {
    "Tshirts": "티셔츠", "Shirts": "셔츠", "Casual Shoes": "스니커즈", "Formal Shoes": "구두",
    "Jeans": "청바지", "Trousers": "슬랙스 바지", "Watches": "시계", "Sports Shoes": "운동화",
    "Handbags": "가방", "Tops": "블라우스", "Jackets": "자켓", "Sweatshirts": "맨투맨",
    "Sunglasses": "선글라스", "Belts": "벨트", "Socks": "양말", "Dresses": "원피스",
    "Flats": "플랫 슈즈", "Sandals": "샌들", "Shorts": "반바지", "Flip Flops": "슬리퍼"
}

ARTICLE_MAP_EN = {
    "Tshirts": "t-shirt", "Shirts": "shirt", "Casual Shoes": "sneakers", "Formal Shoes": "dress shoes",
    "Jeans": "jeans", "Trousers": "trousers", "Watches": "watch", "Sports Shoes": "running shoes",
    "Handbags": "handbag", "Tops": "top", "Jackets": "jacket", "Sweatshirts": "sweatshirt",
    "Sunglasses": "sunglasses", "Belts": "belt", "Socks": "socks", "Dresses": "dress",
    "Flats": "flats", "Sandals": "sandals", "Shorts": "shorts", "Flip Flops": "flip flops"
}

KR_TEXT_TEMPLATES = [
    "가을/겨울 시즌에 입기 좋은 {gender} {color} {item}",
    "요즘 인기 있는 {color} 컬러의 {gender} {item} 추천해줘",
    "출근할 때 편하게 착용할 수 있는 {color} {item}"
]

EN_TEXT_TEMPLATES = [
    "stylish {color} {item} for {gender} suitable for autumn",
    "comfortable daily {color} {item} for {gender}",
    "trendy {color} {item} outfit recommendation for office"
]

def generate_90_bilingual_benchmark_queries():
    csv_path = Path("/Volumes/Studio Cowcowwow Ext/fashion-rag-data/full/fashion-dataset/styles.csv")
    images_dir = Path("/Volumes/Studio Cowcowwow Ext/fashion-rag-data/full/fashion-dataset/images")
    
    if not csv_path.exists():
        print(f"❌ styles.csv not found at {csv_path}")
        return
        
    print(f"📊 Reading metadata from {csv_path}...")
    df = pd.read_csv(csv_path, on_bad_lines="skip").dropna(subset=["id", "masterCategory", "subCategory", "baseColour", "articleType"])
    
    queries = []
    
    valid_rows = []
    for idx, row in df.iterrows():
        item_id = str(row["id"])
        img_path = images_dir / f"{item_id}.jpg"
        if img_path.exists():
            valid_rows.append((row, str(img_path)))
        if len(valid_rows) >= 300:
            break
            
    print(f"✅ Found {len(valid_rows)} valid product items with images.")
    
    # 1. Text-Only Queries (30 items: 15 KR, 15 EN)
    text_samples = valid_rows[:30]
    for idx, (row, img_path) in enumerate(text_samples):
        cat = str(row["masterCategory"])
        subcat = str(row["subCategory"])
        article = str(row["articleType"])
        color_en = str(row["baseColour"])
        gender_en = str(row.get("gender", "Unisex"))
        
        if idx < 15:
            color_kr = COLOR_MAP.get(color_en, color_en)
            gender_kr = GENDER_MAP.get(gender_en, "남녀공용")
            article_kr = ARTICLE_MAP_KR.get(article, article)
            template = KR_TEXT_TEMPLATES[idx % len(KR_TEXT_TEMPLATES)]
            q_text = template.format(gender=gender_kr, color=color_kr, item=article_kr)
            lang = "kr"
        else:
            article_en_str = ARTICLE_MAP_EN.get(article, article.lower())
            template = EN_TEXT_TEMPLATES[idx % len(EN_TEXT_TEMPLATES)]
            q_text = template.format(gender=gender_en.lower(), color=color_en.lower(), item=article_en_str)
            lang = "en"
            
        queries.append({
            "id": len(queries) + 1,
            "query": q_text,
            "query_type": "text",
            "lang": lang,
            "expected_category": cat,
            "expected_subcategory": subcat,
            "expected_color": color_en
        })
        
    # 2. Image-Only Queries (30 items)
    image_samples = valid_rows[30:60]
    for idx, (row, img_path) in enumerate(image_samples):
        cat = str(row["masterCategory"])
        subcat = str(row["subCategory"])
        color_en = str(row["baseColour"])
        
        queries.append({
            "id": len(queries) + 1,
            "query": "",  # Empty text input! Image-Only Vision evaluation
            "image_path": img_path,
            "query_type": "image",
            "expected_category": cat,
            "expected_subcategory": subcat,
            "expected_color": color_en
        })
        
    # 3. Dynamic Item-Aware Multimodal Queries (30 items)
    multimodal_samples = valid_rows[60:90]
    for idx, (row, img_path) in enumerate(multimodal_samples):
        cat = str(row["masterCategory"])
        subcat = str(row["subCategory"])
        article = str(row["articleType"])
        color_en = str(row["baseColour"])
        gender_en = str(row.get("gender", "Unisex"))
        
        article_kr = ARTICLE_MAP_KR.get(article, article)
        article_en = ARTICLE_MAP_EN.get(article, article.lower())
        color_kr = COLOR_MAP.get(color_en, color_en)
        gender_kr = GENDER_MAP.get(gender_en, "남녀공용")
        
        if idx % 4 == 0:
            q_text = f"이 {article_kr} 사진의 스타일 및 분위기와 잘 어울리는 추천 아이템 보여줘"
            exp_cat = cat
            exp_subcat = subcat
            lang = "kr"
        elif idx % 4 == 1:
            q_text = f"recommend fashion items that match the style of this {article_en} in photo"
            exp_cat = cat
            exp_subcat = subcat
            lang = "en"
        elif idx % 4 == 2:
            q_text = f"이 {article_kr} 이미지 느낌에 어울리는 데일리 {gender_kr} 스타일 추천해줘"
            exp_cat = cat
            exp_subcat = subcat
            lang = "kr"
        else:
            q_text = f"suggest matching outfit for this {article_en} shown in the image"
            exp_cat = cat
            exp_subcat = subcat
            lang = "en"
            
        queries.append({
            "id": len(queries) + 1,
            "query": q_text,
            "image_path": img_path,
            "query_type": "multimodal",
            "lang": lang,
            "expected_category": exp_cat,
            "expected_subcategory": exp_subcat,
            "expected_color": color_en
        })
        
    out_file = Path("eval/queries.jsonl")
    with open(out_file, "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
            
    print(f"🎉 Successfully generated DYNAMIC ITEM-AWARE BENCHMARK QUERIES into {out_file}!")
    print(f"  • Text-Only Queries (KR 15, EN 15) : 30")
    print(f"  • Image-Only Queries (Text empty)  : 30")
    print(f"  • Dynamic Item-Aware Multimodal    : 30")

if __name__ == "__main__":
    generate_90_bilingual_benchmark_queries()
