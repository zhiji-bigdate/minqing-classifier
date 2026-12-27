# 县级融媒体民生诉求二分类器

判断一条群众留言是否需要转办（1=需转办，0=不需转办）。

服务对象：兰州市（含榆中县等区县）县级融媒体中心

课程：《大数据与人工智能》实践作业

## 在线演示

https://minqing-classifier-aljgv4wrt83b8eubpsjjjj.streamlit.app

## 文件说明

| 文件 | 说明 |
|---|---|
| app.py | Streamlit 网页应用 |
| model.pkl | 训练好的逻辑回归模型 |
| vectorizer.pkl | TF-IDF 向量器 |
| requirements.txt | 依赖清单 |
| DATA_CARD.md | 数据卡 |
| MODEL_CARD.md | 模型卡 |

## 复现方式

pip install -r requirements.txt
streamlit run app.py

## 模型要点

- 分词：jieba
- 特征：TF-IDF（max_features=5000, min_df=5, ngram=(1,2)）
- 分类器：逻辑回归
- Macro-F1：0.9352（组A默认测试集）

## 防泄漏说明

仅 text 字段入模。reply、source、url、date、note 全部禁用。

实测单用 source 字段建模 F1 即达 0.7234，属发布后信息，已剔除。

## 已知局限

- 缺少具体线索的留言判不准
- c类样本少，仅楼上噪音类可靠
- b类（纯感谢）无样本，无法识别
