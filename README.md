# pyMLV
Python version of the Mid-level Vision Toolbox (MLVToolbox) created by the BWLab at the University of Toronto.


<img src='images/Logo_Banner.png' width=40%> 
<hr>

The Mid-level Vision Toolbox (MLVToolbox) was created by the BWLab at the University of Toronto as a tool for researchers to extract structural properties of contours such as orientation, length, curvature and junctions present in images. MLVToolbox allows researchers to quantify the presence of perceptual organization cues such as mirror symmetry, ribbon symmetry, and taper symmetry using medial axis properties of contours in naturalistic images. MLVToolbox also provides researchers with a free and easy way to extract visual statistics that underlie our experience of surfaces, objects, scenes and even works of art. It will facilitate reproducible experimental stimulus sets using built-in functions that manipulate contours in images based on one or several mid-level vision properties. In addition, MLVToolbox offers several visualization functions for tracing contour orientations, lengths, curvature, junctions, as well as, medial axis properties on computer-generated and artist-generated line drawings. A contour extraction functionality helps users obtain computer-generated line drawings from real-world photographs. To encourage researcher's exploration of its potential, we have provided several example datasets produced using the MLVToolbox.

## Reproducing the fixes in this fork

A 512-pixel line in drawing 57 can have length zero when its coordinates are read as unsigned integers. A second example shows how rotating a T changes its reported angle. The [validation notes](tests/VALIDATION.md) include both examples, the original revision, comparisons with native MATLAB and the limits of the numerical checks.

## Table of Contents
- [Requirements](#Requirements)
- [Usage](#Usage)
- [Datasets](#Datasets)
- [FAQs](#FAQs)
- [References](#References)
- [License](#License)
- [Detailed Function Documentation](https://bwlabtoronto.github.io/pyMLV/)

## Requirements

Use a fresh Python 3.12 environment and run the following commands from the repository root. The core functions and the non-interactive example only need `requirements.txt`.

```sh
python -m pip install -r requirements.txt -c tests/constraints.txt
python demos/contour_example.py --index 57
```

## Usage

The example saves `contour_example.png` with the junctions and the length-weighted orientation histogram. The drawing number is one-based. To work with a drawing directly, start from its coordinates and recompute measurements.

```python
from MLVcode.load_mat import load_drawings
from MLVcode.computeContourProperties import computeContourProperties
from MLVcode.getContourPropertiesStats import getContourPropertiesStats

drawings = load_drawings("dataSets/Snodgrass_Vanderwart/Snodgrass_Vanderwart.mat")
d = computeContourProperties(drawings[56])
d, histograms, bins, names = getContourPropertiesStats(d)
print(len(d["junctions"]))  # 57
```

`load_drawings` drops cached measurements and preserves the drawing coordinates. Python contour and segment IDs start at zero. Use `load_mat` for the original stored fields, including MATLAB's one-based IDs.

For tests and the full dataset check, see [Validation](tests/VALIDATION.md). For the original notebooks, install `python -m pip install -r requirements-notebooks.txt -c tests/constraints.txt` and open them from the `demos` directory in JupyterLab.

- [Contour features](demos/getcontourfeatures_Single.ipynb) computes orientation, length, curvature and junction statistics.
- [Medial axis](demos/getMedialAxis.ipynb) uses a bundled MATLAB rendering. The separate [Python pipeline](MLVcode/computeAllMATfromVecLD.py) can render a vector drawing directly. For the one-based drawings in the MAT files, use `mode="portable"` in both `renderLinedrawing` and `computeMAT` to reproduce the tested MATLAB pixel conventions. See the [code example, measured differences and scope](tests/VALIDATION.md#rendering-and-medial-axes).

**Computing Medial Axis Properties**

<img src='images/medial_axis_transform.png' width=70%> 

Using MLV, one can compute accurate AOF-based medial axis transform (MAT) from binary images. These images can either be rendered from LineDrawing (LD) datastructures (check out renderLinedrawing.m function) or be binary images from other sources. Like the example (bunny) above shows, there are some intermediate steps in the process of extracting MAT, including the extraction of the distance map as well as the extraction of the average outward flux map (AOF). This information along with the skeleton is stored in the MAT computed from a binary image. Please see the following example of a mountain scene where the average outward flux map (AOF) is computed from the binary image. 

Output:

<img src='images/fluxOutput.png' width=70%>

## Datasets

We include several data sets, already processed as vectorized line drawings:

* [TorontoScenes](dataSets/TorontoScenes/TorontoScenes_Readme.md) data set of 475 scene images
* International Affective Picture System ([IAPS](dataSets/IAPS/IAPS_Readme.md))
* A set of 200 [Architectural Scenes](dataSets/ArchitecturalScenes/ArchitecturalScenes_Readme.md)
* The Open Affective Standardized Image Set ([OASIS](dataSets/OASIS/OASIS_Readme.md))
* The 260 line drawings of objects from [Snodgrass and Vanderwart (1980)](dataSets/Snodgrass_Vanderwart/Snodgrass_Vanderwart_Readme.md)

## FAQs

We are working on this section, please make sure to check back here in the future. As of now, please ask your questions on the discussion page of the MLV toolbox available [here](https://github.com/bwlabToronto/pyMLV/discussions). 

## References

If you use the MLV toolbox, we appreciate it if you cite the following papers as appropriate:

Walther, D. B., Farzanfar, D., Han, S., & Rezanejad, M. (2023). The mid-level vision toolbox for computing structural properties of real-world images. *Frontiers in Computer Science*, **5**. [doi: 10.3389/fcomp.2023.1140723](https://doi.org/10.3389/fcomp.2023.1140723)

Rezanejad, M., Downs, G., Wilder, J., Walther, D. B., Jepson, A., Dickinson, S., & Siddiqi, K. (2019). Scene categorization from contours: Medial axis based salience measures. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 4116-4124). [PDF](https://drive.google.com/file/d/1uEVoTjrYzdF-N0ZeR4_B8Le6N4jRtjyf/view?usp=drive_link)

Walther, D. B., & Shen, D. (2014). Nonaccidental properties underlie human categorization of complex natural scenes. *Psychological science*, **25**(4), 851-860. [PDF](https://drive.google.com/file/d/1tVlsjLdlL1mwCbFJhiZ6afGHNXO6-lf-/view?usp=drive_link)

Rezanejad, M., & Siddiqi, K. (2013). Flux graphs for 2D shape analysis (pp. 41-54). Springer London.


```
Bibtex:

@article{walther2023mid,
  title={The mid-level vision toolbox for computing structural properties of real-world images},
  author={Walther, Dirk B and Farzanfar, Delaram and Han, Seohee and Rezanejad, Morteza},
  journal={Frontiers in Computer Sciene},
  volume={5},
  year={2023},
  publisher={Frontiers}
}
@InProceedings{rezanejad2019scene,
author = {Rezanejad, Morteza and Downs, Gabriel and Wilder, John and Walther, Dirk B and Jepson, Allan and Dickinson, Sven and Siddiqi, Kaleem},
title = {Scene Categorization from Contours: Medial Axis Based Salience Measures},
booktitle = {The IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
month = {June},
year = {2019}
}
@article{walther2014nonaccidental,
  title={Nonaccidental properties underlie human categorization of complex natural scenes},
  author={Walther, Dirk B and Shen, Dandan},
  journal={Psychological science},
  volume={25},
  number={4},
  pages={851--860},
  year={2014},
  publisher={Sage Publications Sage CA: Los Angeles, CA}
}
@incollection{rezanejad2013flux,
  title={Flux graphs for 2D shape analysis},
  author={Rezanejad, Morteza and Siddiqi, Kaleem},
  booktitle={Shape Perception in Human and Computer Vision},
  pages={41--54},
  year={2013},
  publisher={Springer}
}

```

## License

The pyMLV toolbox contains various modules from different projects. Please take some time to check licenses on the released files. 


