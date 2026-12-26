import {mount} from "./ask-runtime.js"

const form = document.querySelector("#ask")
const output = form.querySelector("output")
const status = form.querySelector("[role=status]")
const input = form.elements.question

form.addEventListener("submit", async event => {
  event.preventDefault()
  if (form.ariaBusy === "true") return
  if (event.submitter?.value) input.value = event.submitter.value
  form.ariaBusy = "true"
  status.textContent = "Reading screen…"
  const target = document.createElement("div")
  output.replaceChildren(target)
  try {
    const res = await fetch("/api/ask", {method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({question:input.value})})
    if (res.status === 422) {
      status.textContent = (await res.json()).detail
      return
    }
    if (!res.ok) throw Error()
    const render = mount(target)
    let data, pending = "", program = ""
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
    while (true) {
      const {value, done} = await reader.read()
      if (done) break
      pending += value
      const lines = pending.split("\n")
      pending = lines.pop()
      for (const line of lines) {
        const frame = JSON.parse(line)
        if (frame.mode) status.textContent = frame.mode + " · OpenUI"
        if (frame.data) data = frame.data
        if (frame.reset) program = ""
        if (frame.lang) {
          program += frame.lang
          render(data, program, true)
        }
      }
    }
    if (!program || pending) throw Error()
    render(data, program, false)
  } catch {
    output.replaceChildren()
    status.textContent = "Could not load the screen. Try again."
  } finally {
    form.ariaBusy = "false"
  }
})
