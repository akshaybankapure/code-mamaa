// JSON requests to Laravel with the XSRF cookie, for autosave and uploads.
function xsrf() {
    const m = document.cookie.match(/(?:^|; )XSRF-TOKEN=([^;]*)/);
    return m ? decodeURIComponent(m[1]) : '';
}

export async function send(url, method, body) {
    const isForm = body instanceof FormData;
    const res = await fetch(url, {
        method,
        credentials: 'same-origin',
        headers: { Accept: 'application/json', 'X-XSRF-TOKEN': xsrf(), ...(isForm ? {} : { 'Content-Type': 'application/json' }) },
        body: isForm ? body : JSON.stringify(body),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
        const first = data.errors ? Object.values(data.errors).flat()[0] : null;
        const err = new Error(first || data.message || `Request failed (${res.status})`);
        err.status = res.status;
        throw err;
    }
    return data;
}
