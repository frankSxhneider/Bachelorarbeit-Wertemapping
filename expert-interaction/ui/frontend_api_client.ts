import axios, {
  AxiosInstance,
  AxiosResponse,
  AxiosError,
  InternalAxiosRequestConfig,
} from "axios";

import { Envs } from "../utilities/envs";

export const baseURL = Envs.API_BASEURL
  ? Envs.API_BASEURL
  : `http://${window.location.hostname}:7777/api`;

const headers = {
  Accept: "application/json",
  "Content-Type": "application/json",
};

export const server: AxiosInstance = axios.create({
  baseURL,
  headers,
});

// Max reload count to avoid infinite reloads
const MAX_RELOAD_COUNT = 2;

function createRefreshInterceptor(instance: AxiosInstance): void {
  // Fix for request interceptor
  instance.interceptors.request.use((config: InternalAxiosRequestConfig) => {
    if (config.method === "get") {
      config.data = {}; // Send an empty object as the request body
    }
    return config;
  });

  // Fix for response interceptor
  instance.interceptors.response.use(
    (response: AxiosResponse) => {
      // Reset reload count after a successful API call
      sessionStorage.setItem("reloadCount", "0");
      return response; // Pass through successful responses
    },
    async (error: AxiosError) => {
      console.error("Error:", error);

      if (error?.response?.status === 302) {
        const redirectUrl = error.response.headers?.location;
        if (redirectUrl) {
          window.location.href = redirectUrl; // Perform the redirect
        }
        return Promise.reject(error);
      }

      if (
        error.response &&
        error.response.data instanceof Blob &&
        error.response.data.type === "application/json"
      ) {
        try {
          const errorText = await error.response.data.text();
          const errorData = JSON.parse(errorText);
          if (
            error.response.status === 403 &&
            errorData.error_description &&
            errorData.error_description.includes("JWT is expired")
          ) {
            return await instance.request(
              error.config as InternalAxiosRequestConfig
            );
          }
        } catch (e) {
          console.error("Error parsing Blob to JSON", e);
          return Promise.reject(error);
        }
      }

      if (!navigator.onLine) {
        return Promise.reject({
          response: {
            data: {
              errors: [
                {
                  error: true,
                  message:
                    "You are currently offline. Please check your internet connection and try again.",
                },
              ],
            },
          },
        });
      }

      if (
        error?.message &&
        (error.message.includes("Network Error") ||
          error.message.includes("ERR_NAME_NOT_RESOLVED"))
      ) {
        const reloadCount = parseInt(
          sessionStorage.getItem("reloadCount") || "0",
          10
        );

        if (reloadCount < MAX_RELOAD_COUNT) {
          sessionStorage.setItem("reloadCount", (reloadCount + 1).toString());
          sessionStorage.setItem("redirectUrl", window.location.href);
          window.location.reload();
        } else {
          return Promise.reject({
            error: true,
            message:
              "Failed to connect after multiple attempts. Please check your connection.",
          });
        }
      }

      return Promise.reject(error); // Reject the error for all other cases
    }
  );
}

// Apply interceptor to server
createRefreshInterceptor(server);
