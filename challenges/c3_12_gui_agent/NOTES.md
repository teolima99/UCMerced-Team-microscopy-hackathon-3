# 3.12 Notes

## What failed

**What failed.** TEM 200 kV, level 1: five tasks in one layout, where a pop-up list covered the panels and blocked scrolling. `store_image` twice: OCR read "KV" for "kV"; a floating panel was not found. SEM `find_feature`: OCR lost the "µ" of the field width. SEM API sequence: our own zooming had raised the magnification, so the kit asked for a value above the simulator's limit.

## Literature

- **Literature.** In LabOSBench a general vision-language model completes 26 % of whole workflows on other simulators, none on SEM and TEM. The tasks differ, so the scores cannot be compared.

## The two starts of the scored test

- **The test was started twice.** The first start was stopped after 3.5 minutes, because both levels saved SEM images in one folder and counted each other's. By then four tasks of level 1 and three of level 2 were done on the first SEM layout, all passed. The second start used the identical program and an empty folder, and passed them again. The program stores nothing between runs, so it could not profit. The logs of the first start were deleted.

## Versions

- Kit 7043f1d, EDMORE 82263a1. The versions of Dec 16 (32a3b28, 2a342b2) leave the GUI test and the simulators' screens unchanged.
