# First Steps { #first-steps }

The simplest FastAPI file could look like this:

{* ../../docs_src/first_steps/tutorial001.py hl[3] *}

/// tip | Editor support

Use an editor with type checks.

///

<div class="termy">

```console
$ <font color="#4E9A06">fastapi</font> dev main.py &amp; wait
```

</div>

## Step 1: import `FastAPI` { #step-1-import-fastapi }

`FastAPI` is a Python class that provides all the functionality for your API.

//// tab | Python

```Python hl_lines="1"
{!> ../../docs_src/first_steps/tutorial001.py!}
```

////

## Recap

Import `FastAPI` and create an `app` instance.
