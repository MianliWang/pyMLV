function export_pixel_reference(dataFile,outDir,mode,limit)
% Export one reference per drawing. Use a separate directory for each MAT
% file and mode. Only rendering is measured at the original resolution.
% The mask, distance, thinning, flux and skeleton use a 96-pixel long side.
if nargin < 3, mode = 'native'; end
if nargin < 4, limit = inf; end
mode = validatestring(mode,{'native','portable'});
assert(isscalar(limit) && limit > 0 && limit == floor(limit),'Invalid limit');
data = load(dataFile,'vecLD');
count = numel(data.vecLD);
assert(count > 0,'Expected a nonempty vecLD');
if ~isfolder(outDir), mkdir(outDir); end
[~,file,ext] = fileparts(dataFile);
file = [file ext];
fullPixels = 0;
smallPixels = 0;
portableChecks = 0;
for index = 1:min(count,limit)
    raw = data.vecLD(index);
    source = double(raw.imsize(:)');
    assert(numel(source)==2 && all(isfinite(source) & source>=1 & source==floor(source)));
    assert(prod(source)<=double(intmax('uint32')),'Image exceeds sparse index range');
    target = max(1,floor(96*source/max(source) + 0.5));
    % Convert each cell *before* concatenation. Mixed numeric classes can
    % otherwise coerce subpixel endpoints to integers in a batch.
    d.imsize = source;
    d.numContours = double(raw.numContours);
    d.contours = cellfun(@double,raw.contours,'UniformOutput',false);
    assert(numel(d.contours)==d.numContours);
    draw = d;
    if strcmp(mode,'native') && d.numContours > 1
        % One opaque colour, independent line rows. Avoid copying the full
        % RGB image in insertShape once per contour.
        draw.numContours = 1;
        draw.contours = {vertcat(d.contours{:})};
    end
    full = raster(draw,source,mode);
    mask = raster(draw,target,mode);
    if strcmp(mode,'native') && index==1
        assert(isequal(full,raster(d,source,mode)),'Full-size batching changed the mask');
        assert(isequal(mask,raster(d,target,mode)),'Reduced batching changed the mask');
    end
    % One-based linear offsets are a lossless encoding of a binary mask.
    dark = uint32(find(~full));
    clear full
    [flux,skeleton,distance,thin] = extract2DSkeletonFromBinaryImage(mask,0.3,mode);
    assert(all(isfinite(flux(:))) && ~any(isnan(distance(:))));
    distance = single(distance);
    if strcmp(mode,'native') && index<=3
        portable = raster(d,target,'portable');
        same(mask,portable,file,index,'mask');
        [f,s,dist,t] = extract2DSkeletonFromBinaryImage(portable,0.3,'portable');
        same(thin,t,file,index,'thin');
        same(distance,single(dist),file,index,'distance');
        same(skeleton,s,file,index,'skeleton');
        difference = abs(double(f)-double(flux));
        assert(all(difference(:)<=1e-9),'%s drawing %d portable flux max error %g', ...
               file,index,max(difference(:)));
        portableChecks = portableChecks+1;
    end
    save(fullfile(outDir,sprintf('%06d.mat',index)),'file','index','count','mode',...
        'source','target','dark','mask','thin','distance','flux','skeleton','-v7');
    fullPixels = fullPixels+prod(source);
    smallPixels = smallPixels+prod(target);
end
fprintf('EXPORTED %s mode=%s drawings=%d full=%d reduced=%d portableChecks=%d\n',...
        file,mode,min(count,limit),fullPixels,smallPixels,portableChecks);
end

function mask = raster(d,target,mode)
rgb = renderLinedrawing(d,[],target,1,[0 0 0],mode);
assert(isequal(size(rgb),[target(2) target(1) 3]));
mask = rgb(:,:,1)==1;
assert(isequal(rgb(:,:,1),mask) && isequal(rgb(:,:,2),mask) && isequal(rgb(:,:,3),mask),...
       'Expected black pixels on white with no antialiasing');
end

function same(a,b,file,index,field)
assert(isequal(size(a),size(b)),'%s drawing %d portable %s shape',file,index,field);
assert(isequal(a,b),'%s drawing %d portable %s mismatch at %d pixels',...
       file,index,field,nnz(a~=b));
end
