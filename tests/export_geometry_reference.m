function export_geometry_reference(dataFile, referenceFile)
% Export fresh geometric measurements for tests/compare_geometry.py.
% Add the MATLAB MLVcode directory and this tests directory to the path.
% Example (from the Python repository):
%   addpath('../MLV_toolbox/MLVcode'); addpath('tests');
%   export_geometry_reference('drawings.mat','geometry_reference.mat')
% Use a separate output file. The input must contain a vecLD struct array.

if strcmp(dataFile, referenceFile)
    error('Choose a separate reference file.');
end
data = load(dataFile, 'vecLD');
assert(isfield(data,'vecLD') && ~isempty(data.vecLD), 'Expected a nonempty vecLD.');
reference = struct([]);
engine = version;
for n = 1:numel(data.vecLD)
    % Exclude cached measurements, including one-based junction IDs.
    raw = data.vecLD(n);
    drawing = struct();
    drawing.numContours = raw.numContours;
    drawing.contours = raw.contours;
    drawing.imsize = raw.imsize;
    drawing.originalImage = raw.originalImage;
    drawing.lineMethod = raw.lineMethod;
    d = computeContourProperties(drawing);
    s = segmentContoursAtJunctions(d);
    [m,e] = splitLDmiddleSegmentsVsJunctions(d);

    % Include sizes to catch changes of grouping in the concatenated arrays.
    reference(n).segmentCounts = cellfun(@(c) size(c,1), d.contours);
    reference(n).lengths = vertcat(d.lengths{:});
    reference(n).contourLengths = d.contourLengths;
    reference(n).orientations = [d.orientations{:}];
    reference(n).curvatures = [d.curvatures{:}];
    j = d.junctions;
    reference(n).positions = [j.position];
    reference(n).pairCounts = arrayfun(@(x) numel(x.contourIDs), j);
    reference(n).contourIDs = [j.contourIDs];
    reference(n).segmentIDs = [j.segmentIDs];
    reference(n).rayCounts = arrayfun(@(x) numel(x.angles), j);
    reference(n).angles = [j.angles];
    reference(n).minAngle = [j.minAngle];
    reference(n).maxAngle = [j.maxAngle];
    reference(n).types = double([j.type]);
    reference(n).segmentedSizes = cellfun(@(c) size(c,1), s.contours);
    reference(n).segmentedLines = vertcat(s.contours{:});
    reference(n).middleSizes = cellfun(@(c) size(c,1), m.contours);
    reference(n).middleLines = vertcat(m.contours{:});
    reference(n).endsSizes = cellfun(@(c) size(c,1), e.contours);
    reference(n).endsLines = vertcat(e.contours{:});
    rotated = rotateLinedrawing(drawing,31.125);
    clipped = applyCircularAperture(drawing);
    merged = mergeLineSegments(drawing,1);
    reference(n).rotatedSizes = cellfun(@(c) size(c,1), rotated.contours);
    reference(n).rotatedLines = vertcat(rotated.contours{:});
    reference(n).clippedSizes = cellfun(@(c) size(c,1), clipped.contours);
    reference(n).clippedLines = vertcat(clipped.contours{:});
    reference(n).mergedSizes = cellfun(@(c) size(c,1), merged.contours);
    reference(n).mergedLines = vertcat(merged.contours{:});
end
save(referenceFile, 'reference', 'engine', '-v7');
fprintf('Exported geometry for %d drawings with %s.\n', numel(reference), engine);
end
