/* The translation core of IRIS for programs in C and other languages (native/src/ffi.rs says more about the JSON).
   Version 0.x: the interface may still change. Every text is UTF-8. */
#ifndef IRIS_CORE_H
#define IRIS_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* An open route of models. May be used from several threads at once. */
typedef struct iris_route iris_route;

/* An answer of the core: JSON, or data = NULL when there is none. Give it back with iris_core_free. */
typedef struct iris_bytes {
    uint8_t *data;
    size_t length;
} iris_bytes;

enum {
    IRIS_CORE_OK = 0,
    IRIS_CORE_FAILED = 1,   /* the answer is {"error":"..."} */
    IRIS_CORE_CANCELLED = 2 /* the progress function returned 0 */
};

/* Called some times a second, one call at a time but from any thread: how much of the work is done, counted in texts (total
   only at the end); returns 0 to stop. */
typedef int (*iris_progress)(size_t done, size_t total, void *context);

/* "0.1.0" */
const char *iris_core_version(void);

/* raised only when the same models and settings can give another text than before */
uint32_t iris_core_behaviour(void);

/* {"route":[{"pair":"ru-cs","model":"path","adapter":null,"glossary":null,"terms":null}],"memory":null,"avoid":null} */
int iris_core_open(const uint8_t *request, size_t length, iris_route **route, iris_bytes *answer);

/* what the translations are made with; the request of iris_core_open, and "beams"; it can run next to a translation */
int iris_core_provenance(const uint8_t *request, size_t length, iris_bytes *answer);

/* {"texts":["..."],"beams":4,"threads":4} -> {"texts":[{"text":"...","sentences":[...]}]}; progress may be NULL */
int iris_core_translate(const iris_route *route, const uint8_t *request, size_t length, iris_progress progress,
                        void *context, iris_bytes *answer);

/* the bare first model, to compare cores: -> {"results":[{"text":"...","source":[],"output":[],"score_bits":0}]} */
int iris_core_run(const iris_route *route, const uint8_t *request, size_t length, iris_bytes *answer);

void iris_core_close(iris_route *route);
void iris_core_free(iris_bytes answer);

#ifdef __cplusplus
}
#endif

#endif
