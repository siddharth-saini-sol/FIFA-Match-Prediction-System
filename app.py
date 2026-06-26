from flask import Flask, render_template, request, jsonify
import main

app = Flask(__name__)


# ==========================================================
# Home Page
# ==========================================================

@app.route("/")
def index():

    teams = main.get_all_teams()

    teams = sorted(teams)

    return render_template(
        "index.html",
        teams=teams
    )


# ==========================================================
# Prediction
# ==========================================================

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    home_team = data.get("home_team")
    away_team = data.get("away_team")

    if not home_team or not away_team:

        return jsonify({
            "success": False,
            "message": "Please select both teams."
        })

    if home_team == away_team:

        return jsonify({
            "success": False,
            "message": "Home Team and Away Team cannot be the same."
        })

    try:

        prediction = main.predict_match(
            home_team,
            away_team
        )

        return jsonify({
            "success": True,
            "prediction": prediction
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "message": str(e)
        })


# ==========================================================
# Run Application
# ==========================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )