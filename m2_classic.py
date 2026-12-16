from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from harness import train, SEED

def build(df):
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), LinearSVC(random_state=SEED)).fit(df.text, df.label)
pipe = build(train)
def predict(text):
    return pipe.predict([text])[0]
def top_features(n=8):
    vec, clf = pipe.steps[0][1], pipe.steps[1][1]
    names = vec.get_feature_names_out()
    return {c: [str(names[i]) for i in row.argsort()[-n:][::-1]] for c, row in zip(clf.classes_, clf.coef_)}
