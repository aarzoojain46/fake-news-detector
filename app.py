from flask import Flask, render_template, request
import joblib, re, nltk, requests
nltk.download('stopwords')
from nltk.corpus import stopwords

app = Flask(__name__)

# Load model and vectorizer
model = joblib.load('model/model.pkl')
vectorizer = joblib.load('model/vectorizer.pkl')


def clean_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', str(text))
    text = text.lower()
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    return ' '.join(words)


def predict(text):
    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    result = model.predict(vectorized)[0]
    return "REAL" if result else "FAKE"


def fact_check_google(headline):
    api_key = 'AIzaSyD_-KjTL21JylmLu3hgoOLKX_l-mLmN3hs'  
    endpoint = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
    params = {
        'query': headline,
        'key': api_key
    }

    try:
        response = requests.get(endpoint, params=params)
        if response.status_code == 200:
            data = response.json()
            if 'claims' in data and len(data['claims']) > 0:
                review = data['claims'][0]['claimReview'][0]
                return {
                    'rating': review.get('textualRating', 'No Rating'),
                    'url': review.get('url', '#')
                }
    except Exception:
        pass

    return None


# Home route (manual headline check)
@app.route('/', methods=['GET', 'POST'])
def index():
    fact_check = None
    prediction = None
    user_input = ""

    if request.method == 'POST':
        user_input = request.form['headline']
        fact_check = fact_check_google(user_input)

        if not fact_check:
            # Use fallback model prediction
            prediction = predict(user_input)

    return render_template('index.html', fact_check=fact_check, prediction=prediction, headline=user_input)


# News route with fact-check and country switch
@app.route('/news', methods=['GET'])
def news():
    news_api_key = 'ab1d0d9353db4ab5bdab7dcb29ef97d7'  
    country = request.args.get('country', 'us')
    url = f'https://newsapi.org/v2/top-headlines?country={country}&pageSize=10&apiKey={news_api_key}'

    try:
        response = requests.get(url)
        articles = response.json().get('articles', [])
    except Exception:
        articles = []

    headlines = []
    for article in articles:
        title = article.get('title', 'No Title')
        source_url = article.get('url', '#')

        # First try Google fact check
        fact = fact_check_google(title)

        # If not found, use ML model as fallback
        label = None
        if not fact:
            label = predict(title)

        headlines.append({
            'title': title,
            'label': label,
            'url': source_url,
            'fact_check': fact
        })

    return render_template('news.html', headlines=headlines, country=country)


if __name__ == '__main__':
    app.run(debug=True)
