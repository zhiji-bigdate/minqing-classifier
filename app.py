# -*- coding: utf-8 -*-
"""县级融媒民生诉求二分类器（Streamlit 演示应用）

输入：一段群众留言文本（仅 text）
输出：需转办(1) / 不需转办(0) + 置信度 + TF-IDF 权重最高的 5 个关键词
模型：组A（744 条，A/B/C 主训练层不含 id 729）上的 TF-IDF + LogisticRegression
说明：本应用不随包携带任何原始数据；模型文件与本文件位于同一目录。
"""
import os
import re
import sys

import jieba
import joblib
import numpy as np
import streamlit as st

# 让 pickled 的 tokenizer（引用 app.tokenize）无论在何处启动都能被 import 到
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

# 与训练时 run_all.py 完全一致的 137 个停用词（顺序无关，逐字相同）
STOPWORDS = {
    "的", "了", "我", "你", "您", "他", "她", "它", "我们", "你们", "他们", "咱们", "自己",
    "这", "那", "这个", "那个", "这些", "那些", "这里", "那里", "这样", "那样",
    "是", "有", "在", "就", "都", "也", "还", "又", "很", "更", "最", "太", "非常", "比较",
    "和", "与", "及", "或", "或者", "以及", "并", "并且", "而且", "而", "但", "但是", "可是", "不过",
    "因为", "所以", "如果", "虽然", "然后", "同时", "另外", "此外",
    "把", "被", "让", "给", "对", "对于", "关于", "向", "从", "到", "以", "于", "为", "为了", "由",
    "经过", "通过", "着", "过", "得", "地", "吗", "呢", "吧", "啊", "呀", "哦", "嗯", "嘛", "啦", "个",
    "可以", "可能", "应该", "已经", "正在", "将", "将要", "会", "能", "能够", "要",
    "一下", "一些", "一点", "有点", "确实", "其实", "当然", "于是", "因此", "从而", "总之",
    "进行", "等等", "等",
    # 留言/书信套话
    "领导", "领导们", "书记", "县长", "您好", "你好", "尊敬的", "尊敬", "亲爱的",
    "网友", "留言", "反映", "来信", "信件", "回复", "答复", "相关", "有关", "部门", "单位", "同志",
    "希望",
}

HAN2 = re.compile(r"^[\u4e00-\u9fa5]{2,}$")


def tokenize(text):
    """jieba 分词 -> 去停用词 -> 仅保留长度>=2的纯中文词（与训练时一致）。"""
    words = jieba.lcut(str(text))
    return [w for w in words if HAN2.match(w) and w not in STOPWORDS]


@st.cache_resource(show_spinner="加载模型中…")
def load_models():
    """只加载一次模型（缓存），模型用相对本文件的相对路径。"""
    base = os.path.dirname(os.path.abspath(__file__))
    vectorizer = joblib.load(os.path.join(base, "vectorizer.pkl"))
    model = joblib.load(os.path.join(base, "model.pkl"))
    return vectorizer, model


def predict_with_evidence(text, vectorizer, model, top_k=5):
    """返回 (label, confidence, probability_1, top_terms)。

    top_terms: [(term, tfidf_weight, coef, contribution), ...]，
    按输入文本中的 TF-IDF 权重从高到低取前 top_k 个词；
    coef > 0 表示该词把预测推向“需转办(1)”，coef < 0 推向“不需转办(0)”。
    """
    x = vectorizer.transform([text])
    proba = model.predict_proba(x)[0]
    idx = int(np.argmax(proba))
    label = int(model.classes_[idx])
    confidence = float(proba[idx])
    coefs = model.coef_[0]

    row = x.tocsr()
    start, end = row.indptr[0], row.indptr[1]
    col_ids = row.indices[start:end]
    vals = row.data[start:end]
    names = vectorizer.get_feature_names_out()

    terms = [
        (str(names[c]), float(v), float(coefs[c]), float(v * coefs[c]))
        for c, v in zip(col_ids, vals)
    ]
    # 按 TF-IDF 权重（在输入文本中的权重）从高到低排序，取前 top_k
    terms.sort(key=lambda t: (-t[1], -abs(t[3]), t[0]))
    return label, confidence, float(proba[1]), terms[:top_k]


def main():
    st.set_page_config(page_title="县级融媒民生诉求二分类器", page_icon="📋", layout="centered")
    st.title("县级融媒民生诉求二分类器")
    st.caption(
        "输入一条群众留言，模型判断是否需要转办：1 = 需转办（有具体民生事项、明确诉求、可核查线索或涉及公共利益），"
        "0 = 不需转办（政策咨询、感谢、个人私事纠纷、情绪发泄、非本地管辖、宏观建言等）。"
    )

    try:
        vectorizer, model = load_models()
    except Exception as e:  # 模型文件缺失/版本不兼容时给出明确提示
        st.error(
            "模型加载失败：{}: {}\n请确认 model.pkl、vectorizer.pkl 与 app.py 在同一目录，"
            "且 scikit-learn 版本与训练时一致。".format(type(e).__name__, e)
        )
        st.stop()

    st.caption("模型：TF-IDF + LogisticRegression（训练集：组A 744 条，词表 {} 维）".format(
        len(vectorizer.get_feature_names_out())))
    text = st.text_area(
        "粘贴或输入群众留言文本",
        height=220,
        placeholder="示例：我们小区3号楼电梯停运半个月了，物业一直说在等配件，老人出行很不方便，请尽快协调修复。",
    )

    if st.button("判断", type="primary", use_container_width=True):
        if not text or not text.strip():
            st.warning("请先输入一段留言文本。")
            st.stop()
        if len(text.strip()) < 4:
            st.warning("文本太短，请至少输入一句完整的留言。")
            st.stop()

        label, confidence, p1, terms = predict_with_evidence(text, vectorizer, model, top_k=5)

        if label == 1:
            st.success("需转办(1)　置信度 {:.2%}".format(confidence))
        else:
            st.error("不需转办(0)　置信度 {:.2%}".format(confidence))
        st.caption("模型预测为 1 的概率：{:.4f}；为 0 的概率：{:.4f}".format(p1, 1.0 - p1))

        st.subheader("判断依据：TF-IDF 权重最高的 5 个关键词")
        if not terms:
            st.info("输入文本中没有命中词表的词（分词后全部为停用词/单字/非词表词），模型主要依据截距项判断，关键词为空。")
        else:
            if len(terms) < 5:
                st.caption("该文本命中词表的词不足 5 个，列出全部 {} 个。".format(len(terms)))
            for rank, (term, w, coef, contrib) in enumerate(terms, 1):
                direction = "→ 需转办(1)" if coef > 0 else "→ 不需转办(0)"
                st.markdown(
                    "{}. **{}**　TF-IDF 权重 {:.4f} ｜ 模型系数 {:+.4f}（{}）｜ 贡献 {:+.4f}".format(
                        rank, term, w, coef, direction, contrib
                    )
                )

    st.divider()
    st.caption(
        "说明：本应用为课程作业演示，模型仅在 744 条人工标注留言上训练（正类占比约 69.5%，"
        "含 25 条从对照层补入的 c 类样本，结果存在偏置风险）；预测结果仅供参考，不代表任何官方口径。"
        "应用不接收、不存储用户输入内容，也不携带原始数据。"
    )


if __name__ == "__main__":
    main()
