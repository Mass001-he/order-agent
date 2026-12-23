/* 检索练习组件：零依赖，供所有课件复用。
 *
 * 用法（HTML）：
 *   <div class="quiz"
 *        data-question="题干"
 *        data-options="选项 A|选项 B|选项 C|选项 D"
 *        data-answer="1"
 *        data-explain="为什么是这个答案"></div>
 *
 * 行为：先让用户选，再点"检查答案"；答对显示解释，答错允许重选。
 * 全部题目作答后，在末尾显示累计得分（提取练习的自评反馈环）。
 * 所有文本均通过 textContent 写入，不解析任何标记。
 */
(function () {
  "use strict";

  var SCORE_ID = "quiz-score";
  var states = [];

  function buildQuiz(el, index) {
    var question = el.getAttribute("data-question") || "";
    var options = (el.getAttribute("data-options") || "")
      .split("|")
      .map(function (s) { return s.trim(); })
      .filter(function (s) { return s.length > 0; });
    var answer = parseInt(el.getAttribute("data-answer") || "-1", 10);
    var explain = el.getAttribute("data-explain") || "";
    var state = { done: false, right: false };

    el.replaceChildren();

    var q = document.createElement("p");
    q.className = "quiz-q";
    q.textContent = "Q" + (index + 1) + "．" + question;
    el.appendChild(q);

    var opts = document.createElement("div");
    opts.className = "quiz-opts";
    el.appendChild(opts);

    var items = options.map(function (text, i) {
      var label = document.createElement("label");
      label.className = "quiz-opt";

      var radio = document.createElement("input");
      radio.type = "radio";
      radio.name = "quiz-" + index;
      radio.value = String(i);

      var span = document.createElement("span");
      span.textContent = text;

      label.appendChild(radio);
      label.appendChild(span);
      opts.appendChild(label);
      return { input: radio, label: label };
    });

    var actions = document.createElement("div");
    actions.className = "quiz-actions";

    var check = document.createElement("button");
    check.className = "quiz-btn";
    check.type = "button";
    check.textContent = "检查答案";

    var again = document.createElement("button");
    again.className = "quiz-btn ghost";
    again.type = "button";
    again.textContent = "重做本题";
    again.hidden = true;

    actions.appendChild(check);
    actions.appendChild(again);
    el.appendChild(actions);

    var fb = document.createElement("div");
    fb.className = "quiz-fb";
    el.appendChild(fb);

    function selectedIndex() {
      for (var i = 0; i < items.length; i++) {
        if (items[i].input.checked) return i;
      }
      return -1;
    }

    function paint() {
      items.forEach(function (item, i) {
        item.label.classList.remove("correct", "wrong", "locked");
        if (!state.done) return;
        item.label.classList.add("locked");
        if (i === answer) item.label.classList.add("correct");
        else if (item.input.checked) item.label.classList.add("wrong");
        item.input.disabled = true;
      });
      check.hidden = state.done;
      again.hidden = !state.done;
    }

    check.addEventListener("click", function () {
      var pick = selectedIndex();
      if (pick < 0) {
        fb.className = "quiz-fb show no";
        fb.textContent = "先选一个选项再检查。";
        return;
      }
      state.done = true;
      state.right = pick === answer;
      paint();
      fb.className = "quiz-fb show " + (state.right ? "ok" : "no");
      fb.textContent =
        (state.right ? "✔ 正确。" : "✘ 不对，正确答案是 " + "ABCD".charAt(answer) + "。") +
        (explain ? " " + explain : "");
      updateScore();
    });

    again.addEventListener("click", function () {
      state.done = false;
      state.right = false;
      items.forEach(function (item) {
        item.input.checked = false;
        item.input.disabled = false;
      });
      paint();
      fb.className = "quiz-fb";
      fb.textContent = "";
      updateScore();
    });

    return state;
  }

  function updateScore() {
    var box = document.getElementById(SCORE_ID);
    if (!box || !states.length) return;
    var done = states.filter(function (s) { return s.done; });
    var right = done.filter(function (s) { return s.right; });
    box.textContent =
      "本节检索练习：" + right.length + " / " + done.length +
      " 题已答对（共 " + states.length + " 题）。答错的题请回到对应节点重读一遍。";
  }

  function init() {
    var quizzes = Array.prototype.slice.call(document.querySelectorAll(".quiz"));
    states = quizzes.map(buildQuiz);
    updateScore();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
