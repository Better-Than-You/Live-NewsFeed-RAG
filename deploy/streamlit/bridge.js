// Lets the API's chat page run inside Streamlit: /health and /ask go to the Python app
// through Streamlit's component messages instead of HTTP.
(function () {
  var pending = {};
  var ready;
  var chunks = new Promise(function (resolve) { ready = resolve; });

  function post(type, data) {
    window.parent.postMessage(Object.assign({ isStreamlitMessage: true, type: type }, data), '*');
  }
  function json(body, status) {
    return new Response(JSON.stringify(body), { status: status || 200 });
  }

  window.addEventListener('message', function (e) {
    if (e.source !== window.parent || e.data.type !== 'streamlit:render') return;
    var args = e.data.args;
    ready(args.chunks);
    var reply = args.reply;
    if (reply && pending[reply.id]) {
      pending[reply.id](reply);
      delete pending[reply.id];
    }
  });

  window.fetch = async function (url, options) {
    if (url === '/health') return json({ chunks: await chunks });
    var id = Date.now() + '-' + Math.random();
    var question = JSON.parse(options.body).question;
    var answered = new Promise(function (resolve) { pending[id] = resolve; });
    post('streamlit:setComponentValue', { value: { id: id, question: question }, dataType: 'json' });
    var reply = await answered;
    return reply.error ? json({ detail: reply.error }, 500) : json(reply.data);
  };

  post('streamlit:componentReady', { apiVersion: 1 });
})();
