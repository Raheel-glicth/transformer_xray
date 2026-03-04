import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "http://127.0.0.1:8000",
  timeout: 15000,
});

export const postForward = (payload) => api.post("/forward", payload).then((r) => r.data);
export const postAttention = (payload) => api.post("/attention", payload).then((r) => r.data);
export const postLogits = (payload) => api.post("/logits", payload).then((r) => r.data);
export const postActivations = (payload) => api.post("/activations", payload).then((r) => r.data);
export const postCompare = (payload) => api.post("/compare", payload).then((r) => r.data);
