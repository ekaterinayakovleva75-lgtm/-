const API_URL = "https://woqgifms-fastapi-chinese-analyzer.apps-6.websson.cloud";
// ======== Находим элементы ========
const form = document.querySelector("#analyze-form");
const input = document.querySelector("#text-input");
const button = document.querySelector("#submit-btn");
const counter = document.querySelector("#counter");
const result = document.querySelector("#result");
const translation = document.querySelector("#translation");

const MAX_LEN = 2000; // лимит из контракта API
let pending = 0;      // сколько запросов сейчас в работе (разбор и перевод идут одновременно)

// ======== Кнопка и счётчик ========
// Кнопка заблокирована, пока поле пустое или идут запросы
const updateButton = () => {
  button.disabled = pending > 0 || input.value.trim() === "";
};

input.addEventListener("input", () => {
  counter.textContent = `Символов: ${input.value.length} из ${MAX_LEN}`;
  updateButton();
});

// ======== Хелпер для пустых состояний (1.png и 2.png) ========
const createEmptyPlaceholder = (type) => {
  const img = document.createElement("img");
  img.className = "placeholder-img";
  img.alt = "";
  img.setAttribute("aria-hidden", "true");
  img.src = type === "result" ? "1.png" : "2.png";

  const text = document.createElement("p");
  text.className = "placeholder-text";
  text.innerHTML = type === "result"
    ? "Здесь появится<br>уровень сложности текста"
    : "Здесь появится<br>перевод текста";

  return [img, text];
};

// ======== Отрисовка результата ========
const render = (data) => {
  const title = document.createElement("h3");
  title.className = "result-summary";
  title.textContent = `${data.level} · уверенность ${Math.round(data.confidence * 100)}%`;

  const meta = document.createElement("p");
  meta.className = "meta";
  meta.textContent = `Модель: ${data.model_version}`;

  const list = document.createElement("ul");
  Object.entries(data.probabilities).forEach(([name, value]) => {
    const percent = Math.round(value * 100);

    const li = document.createElement("li");
    if (name === data.level) li.className = "top";

    const label = document.createElement("span");
    label.textContent = name;

    const bar = document.createElement("div");
    bar.className = "bar";
    const fill = document.createElement("div");
    fill.className = "fill";
    fill.style.width = `${percent}%`;
    bar.append(fill);

    const num = document.createElement("span");
    num.className = "value";
    num.textContent = `${percent}%`;

    li.append(label, bar, num);
    list.append(li);
  });

  result.append(title, meta, list);
};

// ======== Четыре состояния блока результата ========
const setResultState = (state, payload) => {
  result.textContent = "";
  result.className = `card-body ${state}`; // для CSS: empty / loading / done / error

  if (state === "empty") {
    result.append(...createEmptyPlaceholder("result"));
  } else if (state === "loading") {
    result.textContent = "Разбираю текст…";
  } else if (state === "error") {
    result.textContent = payload;
  } else if (state === "done") {
    render(payload);
  }
};

// ======== Четыре состояния блока перевода ========
const renderTranslation = (data) => {
  const meta = document.createElement("p");
  meta.className = "meta";
  meta.textContent = `Модель: ${data.model_version}`;

  const text = document.createElement("p");
  text.className = "translated";
  text.textContent = data.translation; // textContent: текст не воспринимается как HTML

  translation.append(meta, text);
};

const setTranslationState = (state, payload) => {
  translation.textContent = "";
  translation.className = `card-body ${state}`;

  if (state === "empty") {
    translation.append(...createEmptyPlaceholder("translation"));
  } else if (state === "loading") {
    translation.textContent = "Перевожу текст… (на процессоре это может занять до минуты)";
  } else if (state === "error") {
    translation.textContent = payload;
  } else if (state === "done") {
    renderTranslation(payload);
  }
};

// ======== Запрос к API ========
// Возвращает {data} при успехе или {error: "текст для пользователя"}
const postJson = async (url, text) => {
  let response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });
  } catch (error) {
    // Сетевая ошибка: сервер не запущен или нет соединения
    console.error(error);
    return { error: "Сервис недоступен, попробуйте позже." };
  }

  if (!response.ok) {
    // Ошибка приложения: сервер ответил, в теле {"error": "код", "message": "текст"}
    const data = await response.json().catch(() => null);
    console.error("Ответ сервера:", url, response.status, data);
    return { error: data?.message ?? `Сервер ответил ${response.status}` };
  }

  return { data: await response.json() };
};

// Разбор уровня и перевод запускаются одновременно и не зависят друг от друга:
// если перевод не получился, результат разбора всё равно показывается.
const run = (text) => {
  pending = 2;
  updateButton();
  setResultState("loading");
  setTranslationState("loading");

  const finish = () => {
    pending -= 1;
    updateButton();
  };

// Было: postJson("/api/analyze", text)
postJson(`${API_URL}/api/analyze`, text).then((r) => {
  if (r.error) setResultState("error", r.error);
  else setResultState("done", r.data);
}).finally(finish);

// Было: postJson("/api/translate", text)
postJson(`${API_URL}/api/translate`, text).then((r) => {
  if (r.error) setTranslationState("error", r.error);
  else setTranslationState("done", r.data);
}).finally(finish);
};

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (pending > 0) return; // защита от повторной отправки, пока идут запросы
  run(input.value.trim());
});

// Начальное состояние
setResultState("empty");
setTranslationState("empty");
