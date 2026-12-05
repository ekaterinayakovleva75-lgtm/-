// netlify/functions/api-proxy.js
const fetch = require('node-fetch'); // Убедитесь, что node-fetch установлен в зависимостях

exports.handler = async (event, context) => {
  const API_BASE = 'https://woqgifms-fastapi-chinese-analyzer.apps-6.websson.cloud';
  // event.path будет содержать /api/analyze или /api/translate
  const targetUrl = ${API_BASE}${event.path};

  try {
    const response = await fetch(targetUrl, {
      method: event.httpMethod, // Передаем исходный метод (POST)
      headers: {
        'Content-Type': 'application/json',
        // При необходимости добавьте другие заголовки
      },
      body: event.body, // Передаем тело запроса
    });

    const data = await response.text();
    return {
      statusCode: response.status,
      body: data,
      headers: {
        'Content-Type': 'application/json',
        'Access-Control-Allow-Origin': '*', // Разрешаем CORS
      },
    };
  } catch (error) {
    return { statusCode: 502, body: JSON.stringify({ error: 'Proxy error' }) };
  }
};
