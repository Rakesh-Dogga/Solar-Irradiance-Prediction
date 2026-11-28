
const locationButton = document.getElementById("locationButton");
const manualButton = document.getElementById("manualButton");
const manualForm = document.getElementById("manualForm");
const status = document.getElementById("status");
const results = document.getElementById("results");
const predictionDetails = document.querySelectorAll("[data-prediction-detail]");
const predictionMethodHeading = document.getElementById("predictionMethodHeading");
const educationMethodTitle = predictionMethodHeading.textContent;
const indiaSolarResource = document.getElementById("indiaSolarResource");
const timezone = document.getElementById("timezone");
const radiationValue = document.getElementById("radiation");
const irradianceLevel = document.getElementById("irradianceLevel");
const explanation = document.getElementById("categoryExplanation");
const suggestions = document.getElementById("suggestions");
const pressureInput = document.getElementById("pressureInput");
const pressureError = "Pressure must be greater than 0 inHg.";

let activeRequest;

function setStatus(message, state) {
    status.textContent = message;
    status.dataset.state = state;
}

function validatePressureInput() {
    const pressure = pressureInput.valueAsNumber;
    pressureInput.setCustomValidity(Number.isFinite(pressure) && pressure > 0 ? "" : pressureError);
}

function setBusy(operation) {
    locationButton.disabled = Boolean(operation);
    manualButton.disabled = Boolean(operation);
    locationButton.textContent = operation === "weather"
        ? "Retrieving weather…"
        : "Use My Current Location";
    locationButton.setAttribute("aria-busy", String(operation === "weather"));
}

function startRequest(operation, message) {
    const request = new AbortController();
    activeRequest = request;
    setBusy(operation);
    setStatus(message, "loading");
    return request;
}

function finishRequest(request) {
    if (activeRequest === request) {
        activeRequest = undefined;
        setBusy();
    }
}

function clearPrediction() {
    results.hidden = true;
    if (predictionMethodHeading.closest("#results")) {
        indiaSolarResource.before(...predictionDetails);
        predictionMethodHeading.textContent = educationMethodTitle;
    }
    radiationValue.textContent = "--";
    irradianceLevel.textContent = "--";
    delete irradianceLevel.dataset.irradianceLevel;
    explanation.textContent = "";
    suggestions.replaceChildren();
}

function validTimezone(value) {
    if (!/^[a-z]/i.test(value)) {
        return false;
    }
    try {
        new Intl.DateTimeFormat(undefined, { timeZone: value });
        return true;
    } catch {
        return false;
    }
}

function getTime(value) {
    return typeof value === "string"
        ? value.match(/(?:^|T)((?:[01]\d|2[0-3]):[0-5]\d)(?::[0-5]\d)?$/)?.[1]
        : undefined;
}

function populateForm(data) {
    const weather = data?.weather;
    const values = {
        latitude: data?.latitude,
        longitude: data?.longitude,
        temperatureInput: weather?.temperature_f,
        pressureInput: weather?.pressure_hpa,
        humidityInput: weather?.humidity_percent,
        speedInput: weather?.wind_speed_mph,
        directionInput: weather?.wind_direction_degrees,
    };

    for (const [id, raw] of Object.entries(values)) {
        const field = document.getElementById(id);
        const value = Number(raw);
        if (!["number", "string"].includes(typeof raw) || String(raw).trim() === ""
            || !Number.isFinite(value) || (field.min !== "" && value < Number(field.min))
            || (field.max !== "" && value > Number(field.max))) {
            throw new Error("The weather service returned invalid location or weather values. You can enter them manually.");
        }
        values[id] = value;
    }

    const times = {
        localTimeInput: getTime(weather.time),
        sunriseInput: getTime(weather.sunrise),
        sunsetInput: getTime(weather.sunset),
    };
    if (Object.values(times).some(time => !time) || times.sunriseInput >= times.sunsetInput
        || typeof data.timezone !== "string" || !validTimezone(data.timezone)) {
        throw new Error("The weather service returned invalid local times or timezone. You can enter them manually.");
    }

    const autofill = {
        ...values,
        ...times,
        latitude: values.latitude.toFixed(6),
        longitude: values.longitude.toFixed(6),
        pressureInput: (values.pressureInput / 33.8638866667).toFixed(2),
        timezone: data.timezone,
    };
    for (const [id, value] of Object.entries(autofill)) {
        document.getElementById(id).value = value;
    }
    timezone.setCustomValidity("");
    validatePressureInput();
}

function getIrradianceLevel(radiation) {
    if (radiation <= 0) return "No sunlight";
    if (radiation < 200) return "Poor";
    if (radiation < 500) return "Low";
    if (radiation < 800) return "Moderate";
    if (radiation < 1000) return "Very good";
    return "Optimal";
}

function explainPrediction(level, times) {
    const { local_time, sunrise_time, sunset_time } = times;
    const period = local_time < sunrise_time ? "before sunrise"
        : local_time > sunset_time ? "after sunset" : "during daylight";

    if (period !== "during daylight") {
        return [
            `The supplied local time is ${period}. Low or negligible solar irradiance is expected outside daylight hours.`,
            "Compare predictions during daylight hours using weather values for those times.",
        ];
    }

    if (["No sunlight", "Poor", "Low"].includes(level)) {
        return [
            "The model estimates relatively low incoming solar power during daylight under the supplied conditions.",
            "Try predictions for other daylight hours or different weather conditions.",
        ];
    }

    const amount = level === "Moderate" ? "moderate" : "substantial";
    return [
        `The model estimates ${amount} incoming solar power during daylight. Irradiance describes sunlight reaching a surface. A panel’s electrical output also depends on the equipment and installation.`,
        "Compare predictions at different daylight hours to see how the estimate changes.",
    ];
}

function displayPrediction(data, times) {
    const radiation = data?.radiation_w_m2;
    if (!Number.isFinite(radiation)) {
        throw new Error("The prediction response did not contain a valid irradiance value.");
    }

    const level = getIrradianceLevel(radiation);
    const [meaning, suggestion] = explainPrediction(level, times);
    radiationValue.textContent = radiation.toFixed(2);
    irradianceLevel.textContent = level;
    irradianceLevel.dataset.irradianceLevel = level;
    explanation.textContent = meaning;

    const item = document.createElement("li");
    item.textContent = suggestion;
    suggestions.replaceChildren(item);
    results.append(...predictionDetails);
    predictionMethodHeading.textContent = "How Was This Prediction Calculated?";
    results.hidden = false;
    setStatus(`Predicted irradiance is ${radiation.toFixed(2)} W/m². Irradiance level: ${level}.`, "success");
}

async function postJson(url, payload, request, failureMessage) {
    let response;
    let data;
    try {
        response = await fetch(url, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
            signal: request.signal,
        });
        data = await response.json();
    } catch {
        throw new Error(failureMessage);
    }

    if (!response.ok) {
        throw new Error(data?.error || failureMessage);
    }
    return data;
}

locationButton.addEventListener("click", () => {
    if (activeRequest) return;
    if (!navigator.geolocation) {
        setStatus("Geolocation is unavailable in this browser. You can enter the weather manually.", "error");
        return;
    }

    const request = startRequest("weather", "Requesting your location…");
    navigator.geolocation.getCurrentPosition(async ({ coords }) => {
        if (request.signal.aborted) return;
        setStatus("Fetching current weather…", "loading");
        try {
            const data = await postJson("/get-location-weather", {
                latitude: coords.latitude,
                longitude: coords.longitude,
            }, request, "Could not retrieve current weather. Try again or enter the values manually.");

            if (request.signal.aborted) return;
            populateForm(data);
            clearPrediction();
            setStatus("Weather and local times filled in. Review the values before predicting.", "success");
        } catch (error) {
            if (!request.signal.aborted) setStatus(error.message, "error");
        } finally {
            finishRequest(request);
        }
    }, error => {
        if (request.signal.aborted) return;
        const messages = {
            1: "Location permission was denied. You can enter weather and local times manually.",
            2: "Your location is currently unavailable. Try again or enter the values manually.",
            3: "The location request timed out. Try again or enter the values manually.",
        };
        setStatus(messages[error.code] || "Unable to retrieve your location.", "error");
        finishRequest(request);
    }, { enableHighAccuracy: false, timeout: 10000, maximumAge: 300000 });
});

timezone.addEventListener("input", () => timezone.setCustomValidity(""));
pressureInput.addEventListener("input", validatePressureInput);
pressureInput.addEventListener("invalid", () => {
    validatePressureInput();
    setStatus(pressureError, "error");
});

manualForm.addEventListener("submit", async event => {
    event.preventDefault();
    if (activeRequest) return;
    validatePressureInput();
    if (!manualForm.reportValidity()) return;

    const zone = timezone.value.trim();
    if (zone && !validTimezone(zone)) {
        const message = "Enter a valid IANA timezone, such as Asia/Kolkata or Europe/London.";
        timezone.setCustomValidity(message);
        timezone.reportValidity();
        setStatus(message, "error");
        return;
    }

    const data = {
        temperature: document.getElementById("temperatureInput").valueAsNumber,
        pressure: pressureInput.valueAsNumber,
        humidity: document.getElementById("humidityInput").valueAsNumber,
        speed: document.getElementById("speedInput").valueAsNumber,
        wind_direction: document.getElementById("directionInput").valueAsNumber,
        local_time: document.getElementById("localTimeInput").value,
        sunrise_time: document.getElementById("sunriseInput").value,
        sunset_time: document.getElementById("sunsetInput").value,
    };

    clearPrediction();
    const request = startRequest("prediction", "Generating the irradiance estimate…");
    try {
        const result = await postJson("/predict-manual", data, request, "Could not get an irradiance estimate. Try again.");
        if (!request.signal.aborted) displayPrediction(result, data);
    } catch (error) {
        if (!request.signal.aborted) setStatus(error.message, "error");
    } finally {
        finishRequest(request);
    }
});

manualForm.addEventListener("reset", () => {
    activeRequest?.abort();
    activeRequest = undefined;
    setBusy();
    timezone.setCustomValidity("");
    pressureInput.setCustomValidity("");
    clearPrediction();
    setStatus("", "");
});
