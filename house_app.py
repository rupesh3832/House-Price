from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load your trained model
model = pickle.load(open('trained_model.pkl', 'rb'))

@app.route('/', methods=['GET', 'POST'])
def predict_price_view():
    if request.method == 'GET':
        return render_template("predict_house.html")

    elif request.method == 'POST':
        try:
            s = float(request.form["size"])
            b1 = float(request.form["bedrooms"])
            b2 = float(request.form["bathrooms"])
            age = float(request.form["age"])
            d = float(request.form["distance"])

            # Make prediction using model
            features = [[s, b1, b2, age, d]]
            price_arr = model.predict(features)

            # FIX: Convert NumPy value → float → round
            price = round(float(price_arr[0]), 2)

            return render_template("predict_house.html", predicted_price=price)

        except Exception as e:
            return render_template("predict_house.html", error=str(e))

if __name__ == '__main__':
    app.run(debug=True)
