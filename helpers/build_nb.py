import nbformat as nbf

def build_notebook(out_path, cells):
    """cells: list of tuples (kind, source). kind in {'md', 'code'}."""
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
        for kind, src in cells
    ]
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": []},
        "accelerator": "GPU",
    }
    with open(out_path, "w") as f:
        nbf.write(nb, f)

if __name__ == "__main__":
    print("OK")
