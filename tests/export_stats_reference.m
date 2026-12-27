function export_stats_reference(inputPath, outputPath)
% Recompute statistics using the MATLAB MLV toolbox from the MATLAB path.
% Call with the source MAT file and a new reference file, for example:
%   addpath('../MLV_toolbox/MLVcode'); addpath('tests');
%   export_stats_reference('Snodgrass_Vanderwart.mat', 'stats_reference.mat')
if strcmp(inputPath, outputPath)
    error('Choose a separate reference file.');
end
source = load(inputPath, 'vecLD');
assert(isfield(source,'vecLD') && ~isempty(source.vecLD), 'Expected a nonempty vecLD.');
engine = version;
stats = {'orientation','horver','length','curvature','junctions'};
averages = {'orientation','length','curvature','junctions'};
fields = {'sumOrientationHistogram','sumHorVerHistogram','sumLengthHistogram',...
          'sumCurvatureHistogram','junctionTypeHistogram','junctionAngleHistogram',...
          'orientationHistograms','normOrientationHistograms','HorVerHistograms',...
          'curvatureHistograms','normCurvatureHistograms','lengthHistograms',...
          'normLengthHistograms','junctionContourHistograms','normJunctionContourHistograms',...
          'normSumCurvatureHistogram','normSumLengthHistogram','normSumOrientationHistogram',...
          'normJunctionTypeHistogram','normJunctionAngleHistogram','lengthBins',...
          'curvatureBins','orientationBins','HorVerBins','junctionAngleBins'};
reference = struct([]);
for i = 1:numel(source.vecLD)
    % Do not reuse any cached measurements, including one-based junctions.
    raw = source.vecLD(i);
    d.numContours = raw.numContours;
    d.imsize = raw.imsize;
    d.contours = raw.contours;
    measured = computeContourProperties(d);
    measured = getContourPropertiesStats(measured, stats);
    for k = 1:numel(fields)
        reference(i).(fields{k}) = measured.(fields{k});
    end
    for k = 1:numel(averages)
        reference(i).(['avg_' averages{k}]) = averageProperty(measured, averages{k});
    end
end
save(outputPath, 'reference', 'engine', '-v7');
fprintf('Exported statistics for %d drawings with %s.\n', numel(reference), engine);
end
