const problemInput = document.getElementById("problem");
const charCount = document.getElementById("charCount");

const predictButton = document.getElementById("predictButton");
const loading = document.getElementById("loading");
const errorBlock = document.getElementById("error");
const resultBlock = document.getElementById("result");

problemInput.addEventListener("input", () => {
    charCount.textContent = problemInput.value.length;
});

async function predict() {
    const text = problemInput.value.trim();

    // Сбрасываем предыдущий результат
    errorBlock.classList.add("hidden");
    resultBlock.classList.add("hidden");

    if (text.length < 3) {
        errorBlock.textContent =
            "Введите описание проблемы (минимум 3 символа).";

        errorBlock.classList.remove("hidden");
        return;
    }

    predictButton.disabled = true;
    loading.classList.remove("hidden");

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                text: text
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Не удалось выполнить классификацию"
            );
        }

        document.getElementById("specialistName").textContent =
            data.specialist;

        document.getElementById("className").textContent =
            "Класс модели: " + data.class;

        document.getElementById("inferenceTime").textContent =
            data.inference_time_ms;

        resultBlock.classList.remove("hidden");

    } catch (error) {
        errorBlock.textContent = error.message;
        errorBlock.classList.remove("hidden");

    } finally {
        loading.classList.add("hidden");
        predictButton.disabled = false;
    }
}