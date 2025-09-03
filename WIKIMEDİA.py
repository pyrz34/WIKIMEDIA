#################################################
# WIKI 1 - Metin Ön İşleme ve Görselleştirme (NLP - Text Preprocessing & Text Visualization)
#################################################

import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from nltk.corpus import stopwords
from textblob import Word, TextBlob
from warnings import filterwarnings

filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', lambda x: '%.2f' % x)
pd.set_option('display.width', 200)

# Dataset yükleme
df = pd.read_csv("wiki_data.csv", index_col=0, encoding="utf-8")
df = df[:2000]


#################################################
# Ön İşleme Fonksiyonları
#################################################

def clean_text(text):
    """Küçük harf, noktalama ve sayılardan arındırır"""
    text = text.str.lower()
    text = text.str.replace(r'[^\w\s]', '', regex=True)  # Noktalama temizleme
    text = text.str.replace(r'\n', ' ', regex=True)  # Satır sonlarını sil
    text = text.str.replace(r'\d+', '', regex=True)  # Sayıları temizle
    return text


def remove_stopwords(text):
    """Stopwords (önemsiz kelimeler) temizleme"""
    sw = stopwords.words('english')
    text = text.apply(lambda x: " ".join(i for i in x.split() if i not in sw))
    return text


#################################################
# Ana Fonksiyon
#################################################

def wiki_preprocess(text, Barplot=False, Wordcloud=False):
    """
    Textler üzerinde ön işleme ve görselleştirme yapar.

    :param text: DataFrame sütunu
    :param Barplot: True olursa terim frekansı barplot çizer
    :param Wordcloud: True olursa Wordcloud çizer
    :return: temizlenmiş metin
    """

    # Temizlik
    text = text.str.lower()
    text = text.str.replace(r'[^\w\s]', '', regex=True)
    text = text.str.replace(r'\n', ' ', regex=True)
    text = text.str.replace(r'\d+', '', regex=True)

    # Stopwords
    sw = stopwords.words('english')
    text = text.apply(lambda x: " ".join(i for i in x.split() if i not in sw))

    # Rarewords
    freq = pd.Series(" ".join(text).split()).value_counts()
    rare = freq[-1000:].index
    text = text.apply(lambda x: " ".join(i for i in x.split() if i not in rare))

    # Görselleştirme
    if Barplot:
        tf = text.apply(lambda x: pd.value_counts(x.split(" "))).sum(axis=0).reset_index()
        tf.columns = ["words", "tf"]
        tf[tf["tf"] > 2000].plot.bar(x="words", y="tf")
        plt.show()

    if Wordcloud:
        all_text = " ".join(i for i in text)
        wordcloud = WordCloud(max_font_size=50,
                              max_words=100,
                              background_color="white").generate(all_text)
        plt.figure()
        plt.imshow(wordcloud, interpolation="bilinear")
        plt.axis("off")
        plt.show()

    return text


#################################################
# Kullanım
#################################################

df["text"] = wiki_preprocess(df["text"])
df["text"] = wiki_preprocess(df["text"], Barplot=True, Wordcloud=True)
