/* =====================================================================
   FIFA MATCH PREDICTOR — script.js
   Vanilla JavaScript (ES6+) — Flask Integration
   No jQuery, No Axios, No Frameworks
   ===================================================================== */

'use strict';

/* ---------------------------------------------------------------------
   1. CONSTANTS & CONFIG
   --------------------------------------------------------------------- */

const PREDICT_ENDPOINT = '/predict';
const FETCH_TIMEOUT_MS = 15000; // 15 seconds
const BAR_ANIMATION_DELAY_MS = 100;

// Maps numeric prediction codes to readable labels (fallback support)
const PREDICTION_LABEL_MAP = {
  0: 'Away Win',
  1: 'Draw',
  2: 'Home Win'
};

// Emoji prefixes for each outcome label
const PREDICTION_EMOJI_MAP = {
  'Home Win': '🏆',
  'Draw': '🤝',
  'Away Win': '✈'
};

/* ---------------------------------------------------------------------
   2. DOM ELEMENT REFERENCES
   --------------------------------------------------------------------- */

const elements = {
  homeTeam: document.getElementById('homeTeam'),
  awayTeam: document.getElementById('awayTeam'),
  predictBtn: document.getElementById('predictBtn'),
  loading: document.getElementById('loading'),
  message: document.getElementById('message'),

  // Random Forest elements
  rfCard: document.getElementById('rfCard'),
  rfPrediction: document.getElementById('rfPrediction'),
  rfConfidence: document.getElementById('rfConfidence'),
  rfHomeBar: document.getElementById('rfHomeBar'),
  rfDrawBar: document.getElementById('rfDrawBar'),
  rfAwayBar: document.getElementById('rfAwayBar'),
  rfHomeText: document.getElementById('rfHomeText'),
  rfDrawText: document.getElementById('rfDrawText'),
  rfAwayText: document.getElementById('rfAwayText'),

  // XGBoost elements
  xgbCard: document.getElementById('xgbCard'),
  xgbPrediction: document.getElementById('xgbPrediction'),
  xgbConfidence: document.getElementById('xgbConfidence'),
  xgbHomeBar: document.getElementById('xgbHomeBar'),
  xgbDrawBar: document.getElementById('xgbDrawBar'),
  xgbAwayBar: document.getElementById('xgbAwayBar'),
  xgbHomeText: document.getElementById('xgbHomeText'),
  xgbDrawText: document.getElementById('xgbDrawText'),
  xgbAwayText: document.getElementById('xgbAwayText')
};

// Tracks whether a prediction request is currently in flight
let isRequestInProgress = false;

/* ---------------------------------------------------------------------
   3. ENTRY POINT — WAIT FOR DOM
   --------------------------------------------------------------------- */

document.addEventListener('DOMContentLoaded', () => {
  initializeApp();
});

/**
 * Initializes event listeners and starting UI state.
 */
function initializeApp() {
  if (elements.predictBtn) {
    elements.predictBtn.addEventListener('click', handlePredictClick);
  }

  hideLoading();
  hideError();
  hideResultCards();
}

/* ---------------------------------------------------------------------
   4. MAIN CLICK HANDLER
   --------------------------------------------------------------------- */

/**
 * Handles the Predict Match button click:
 * validates input, triggers the API call, and renders results.
 */
async function handlePredictClick() {
  if (isRequestInProgress) {
    return; // Prevent multiple simultaneous requests
  }

  const homeTeam = elements.homeTeam.value;
  const awayTeam = elements.awayTeam.value;

  hideError();

  const validationError = validateTeamSelection(homeTeam, awayTeam);
  if (validationError) {
    showError(validationError);
    return;
  }

  clearOldPrediction();

  try {
    isRequestInProgress = true;
    setButtonLoadingState(true);
    showLoading();
    hideResultCards();

    const responseData = await fetchPrediction(homeTeam, awayTeam);

    handlePredictionResponse(responseData);
  } catch (error) {
    handleRequestError(error);
  } finally {
    isRequestInProgress = false;
    setButtonLoadingState(false);
    hideLoading();
  }
}

/* ---------------------------------------------------------------------
   5. VALIDATION
   --------------------------------------------------------------------- */

/**
 * Validates the home/away team selection.
 * @param {string} homeTeam
 * @param {string} awayTeam
 * @returns {string|null} Error message, or null if valid.
 */
function validateTeamSelection(homeTeam, awayTeam) {
  if (!homeTeam) {
    return 'Please select a Home Team.';
  }

  if (!awayTeam) {
    return 'Please select an Away Team.';
  }

  if (homeTeam === awayTeam) {
    return 'Home Team and Away Team cannot be the same.';
  }

  return null;
}

/* ---------------------------------------------------------------------
   6. FETCH API LOGIC
   --------------------------------------------------------------------- */

/**
 * Sends the prediction request to the Flask backend.
 * Includes a manual timeout using AbortController.
 * @param {string} homeTeam
 * @param {string} awayTeam
 * @returns {Promise<Object>} Parsed JSON response from the server.
 */
async function fetchPrediction(homeTeam, awayTeam) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);

  try {
    const response = await fetch(PREDICT_ENDPOINT, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Accept': 'application/json'
      },
      body: JSON.stringify({
        home_team: homeTeam,
        away_team: awayTeam
      }),
      signal: controller.signal
    });

    clearTimeout(timeoutId);

    if (!response.ok) {
      throw new Error(`Server responded with status ${response.status}`);
    }

    const data = await response.json();
    return data;
  } catch (error) {
    clearTimeout(timeoutId);
    throw error;
  }
}

/**
 * Routes the raw server response to success/failure handling.
 * @param {Object} responseData
 */
function handlePredictionResponse(responseData) {
  if (!responseData || typeof responseData !== 'object') {
    showError('Received an unexpected response from the server.');
    return;
  }

  if (responseData.success === false) {
    const message = responseData.message || 'An unknown error occurred.';
    showError(message);
    return;
  }

  if (responseData.success === true && responseData.prediction) {
    renderPredictions(responseData.prediction);
    return;
  }

  showError('The server response was missing prediction data.');
}

/**
 * Central error handler for fetch/network/timeout failures.
 * @param {Error} error
 */
function handleRequestError(error) {
  if (error.name === 'AbortError') {
    showError('The request timed out. Please try again.');
    return;
  }

  if (error instanceof TypeError) {
    showError('Network error. Please check your connection and try again.');
    return;
  }

  showError(error.message || 'Something went wrong while fetching the prediction.');
}

/* ---------------------------------------------------------------------
   7. RENDERING RESULTS
   --------------------------------------------------------------------- */

/**
 * Renders both model predictions and reveals the result cards.
 * @param {Object} prediction - Contains random_forest and xgboost objects.
 */
function renderPredictions(prediction) {
  if (prediction.random_forest) {
    updateRandomForest(prediction.random_forest);
  }

  if (prediction.xgboost) {
    updateXGBoost(prediction.xgboost);
  }

  showResultCards();
  scrollToResults();
}

/**
 * Updates the Random Forest prediction card.
 * @param {Object} rfData - { prediction, probability: [away, draw, home] }
 */
function updateRandomForest(rfData) {
  const label = getPredictionLabel(rfData.prediction);
  const probabilities = rfData.probability || [];

  setPredictionText(elements.rfPrediction, label);
  setConfidenceText(elements.rfConfidence, getConfidence(probabilities));

  fadeInCard(elements.rfCard);

  updateProbabilityBars(probabilities, {
    homeBar: elements.rfHomeBar,
    drawBar: elements.rfDrawBar,
    awayBar: elements.rfAwayBar,
    homeText: elements.rfHomeText,
    drawText: elements.rfDrawText,
    awayText: elements.rfAwayText
  });
}

/**
 * Updates the XGBoost prediction card.
 * @param {Object} xgbData - { prediction, probability: [away, draw, home] }
 */
function updateXGBoost(xgbData) {
  const label = getPredictionLabel(xgbData.prediction);
  const probabilities = xgbData.probability || [];

  setPredictionText(elements.xgbPrediction, label);
  setConfidenceText(elements.xgbConfidence, getConfidence(probabilities));

  fadeInCard(elements.xgbCard);

  updateProbabilityBars(probabilities, {
    homeBar: elements.xgbHomeBar,
    drawBar: elements.xgbDrawBar,
    awayBar: elements.xgbAwayBar,
    homeText: elements.xgbHomeText,
    drawText: elements.xgbDrawText,
    awayText: elements.xgbAwayText
  });
}

/* ---------------------------------------------------------------------
   8. PREDICTION LABEL HELPERS
   --------------------------------------------------------------------- */

/**
 * Resolves a prediction value (string or numeric code) into a
 * readable, emoji-prefixed label.
 * @param {string|number} predictionValue
 * @returns {string} e.g. "🏆 Home Win"
 */
function getPredictionLabel(predictionValue) {
  let label;

  if (typeof predictionValue === 'string') {
    label = predictionValue;
  } else if (typeof predictionValue === 'number') {
    label = PREDICTION_LABEL_MAP[predictionValue] || 'Unknown';
  } else {
    label = 'Unknown';
  }

  const emoji = PREDICTION_EMOJI_MAP[label] || '⚽';
  return `${emoji} ${label}`;
}

/* ---------------------------------------------------------------------
   9. CONFIDENCE HELPERS
   --------------------------------------------------------------------- */

/**
 * Calculates confidence as the highest probability in the array.
 * @param {number[]} probabilities - e.g. [0.21, 0.18, 0.61]
 * @returns {string} e.g. "61.0%"
 */
function getConfidence(probabilities) {
  if (!Array.isArray(probabilities) || probabilities.length === 0) {
    return '0.0%';
  }

  const highest = Math.max(...probabilities);
  return `${(highest * 100).toFixed(1)}%`;
}

/**
 * Writes the "Confidence: XX.X%" text into the given element.
 * @param {HTMLElement} element
 * @param {string} confidenceText
 */
function setConfidenceText(element, confidenceText) {
  if (!element) return;
  element.textContent = `Confidence: ${confidenceText}`;
}

/**
 * Writes the prediction label text into the given element.
 * @param {HTMLElement} element
 * @param {string} labelText
 */
function setPredictionText(element, labelText) {
  if (!element) return;
  element.textContent = labelText;
}

/* ---------------------------------------------------------------------
   10. PROGRESS BAR HELPERS
   --------------------------------------------------------------------- */

/**
 * Updates and animates the three outcome bars (Home / Draw / Away)
 * for a given model's probability array.
 * Probability order assumed as: [away, draw, home].
 * @param {number[]} probabilities
 * @param {Object} barRefs - DOM element references for bars/text
 */
function updateProbabilityBars(probabilities, barRefs) {
  if (!Array.isArray(probabilities) || probabilities.length < 3) {
    return;
  }

  const awayPercent = probabilityToPercent(probabilities[0]);
  const drawPercent = probabilityToPercent(probabilities[1]);
  const homePercent = probabilityToPercent(probabilities[2]);

  // Set percentage text immediately
  setBarText(barRefs.homeText, homePercent);
  setBarText(barRefs.drawText, drawPercent);
  setBarText(barRefs.awayText, awayPercent);

  // Reset bars to 0% before animating to the final width
  resetProgressBar(barRefs.homeBar);
  resetProgressBar(barRefs.drawBar);
  resetProgressBar(barRefs.awayBar);

  // Slight delay ensures the browser registers the 0% state first
  setTimeout(() => {
    animateProgressBar(barRefs.homeBar, homePercent);
    animateProgressBar(barRefs.drawBar, drawPercent);
    animateProgressBar(barRefs.awayBar, awayPercent);
  }, BAR_ANIMATION_DELAY_MS);
}

/**
 * Converts a decimal probability (e.g. 0.62) into a whole percentage (62).
 * @param {number} probability
 * @returns {number}
 */
function probabilityToPercent(probability) {
  if (typeof probability !== 'number' || isNaN(probability)) {
    return 0;
  }
  return Math.round(probability * 100);
}

/**
 * Resets a progress bar's width to 0% (pre-animation state).
 * @param {HTMLElement} barElement
 */
function resetProgressBar(barElement) {
  if (!barElement) return;
  barElement.style.width = '0%';
}

/**
 * Animates a progress bar's width to the target percentage.
 * Relies on a CSS transition defined on the bar's width property.
 * @param {HTMLElement} barElement
 * @param {number} percent
 */
function animateProgressBar(barElement, percent) {
  if (!barElement) return;
  barElement.style.width = `${percent}%`;
}

/**
 * Sets the percentage label text next to a progress bar.
 * @param {HTMLElement} textElement
 * @param {number} percent
 */
function setBarText(textElement, percent) {
  if (!textElement) return;
  textElement.textContent = `${percent}%`;
}

/* ---------------------------------------------------------------------
   11. LOADING STATE HELPERS
   --------------------------------------------------------------------- */

/**
 * Reveals the loading indicator.
 */
function showLoading() {
  if (!elements.loading) return;
  elements.loading.classList.add('show');
  elements.loading.classList.remove('hidden');
}

/**
 * Hides the loading indicator.
 */
function hideLoading() {
  if (!elements.loading) return;
  elements.loading.classList.remove('show');
  elements.loading.classList.add('hidden');
}

/**
 * Toggles the Predict button's disabled/loading appearance.
 * @param {boolean} isLoading
 */
function setButtonLoadingState(isLoading) {
  if (!elements.predictBtn) return;

  elements.predictBtn.disabled = isLoading;
  elements.predictBtn.textContent = isLoading ? 'Predicting...' : 'Predict Match';
}

/* ---------------------------------------------------------------------
   12. ERROR MESSAGE HELPERS
   --------------------------------------------------------------------- */

/**
 * Displays an error message inside the message div.
 * @param {string} text
 */
function showError(text) {
  if (!elements.message) return;

  elements.message.textContent = text;
  elements.message.classList.add('show');
  elements.message.classList.remove('hidden');
}

/**
 * Hides and clears the error message div.
 */
function hideError() {
  if (!elements.message) return;

  elements.message.textContent = '';
  elements.message.classList.remove('show');
  elements.message.classList.add('hidden');
}

/* ---------------------------------------------------------------------
   13. RESULT CARD VISIBILITY HELPERS
   --------------------------------------------------------------------- */

/**
 * Shows both prediction result cards.
 */
function showResultCards() {
  toggleCardVisibility(elements.rfCard, true);
  toggleCardVisibility(elements.xgbCard, true);
}

/**
 * Hides both prediction result cards.
 */
function hideResultCards() {
  toggleCardVisibility(elements.rfCard, false);
  toggleCardVisibility(elements.xgbCard, false);
}

/**
 * Toggles a card's visibility via the shared utility classes.
 * @param {HTMLElement} cardElement
 * @param {boolean} isVisible
 */
function toggleCardVisibility(cardElement, isVisible) {
  if (!cardElement) return;

  if (isVisible) {
    cardElement.classList.remove('hidden');
    cardElement.classList.add('show');
  } else {
    cardElement.classList.remove('show');
    cardElement.classList.add('hidden');
  }
}

/**
 * Triggers the fade-in animation class on a result card.
 * @param {HTMLElement} cardElement
 */
function fadeInCard(cardElement) {
  if (!cardElement) return;

  cardElement.classList.remove('fade');
  // Force reflow so the animation can re-trigger on repeated predictions
  void cardElement.offsetWidth;
  cardElement.classList.add('fade');
}

/* ---------------------------------------------------------------------
   14. CLEANUP / RESET HELPERS
   --------------------------------------------------------------------- */

/**
 * Clears any previously rendered prediction data before a new request.
 * Resets text fields and progress bars to their default state.
 */
function clearOldPrediction() {
  setPredictionText(elements.rfPrediction, '');
  setPredictionText(elements.xgbPrediction, '');

  setConfidenceText(elements.rfConfidence, '0.0%');
  setConfidenceText(elements.xgbConfidence, '0.0%');

  resetProgressBar(elements.rfHomeBar);
  resetProgressBar(elements.rfDrawBar);
  resetProgressBar(elements.rfAwayBar);
  resetProgressBar(elements.xgbHomeBar);
  resetProgressBar(elements.xgbDrawBar);
  resetProgressBar(elements.xgbAwayBar);

  setBarText(elements.rfHomeText, 0);
  setBarText(elements.rfDrawText, 0);
  setBarText(elements.rfAwayText, 0);
  setBarText(elements.xgbHomeText, 0);
  setBarText(elements.xgbDrawText, 0);
  setBarText(elements.xgbAwayText, 0);
}

/* ---------------------------------------------------------------------
   15. SCROLL HELPER
   --------------------------------------------------------------------- */

/**
 * Smoothly scrolls the viewport to the result cards after a
 * successful prediction.
 */
function scrollToResults() {
  if (!elements.rfCard) return;

  elements.rfCard.scrollIntoView({
    behavior: 'smooth',
    block: 'start'
  });
}

